#pragma once
#include <zlib.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct SymCsrMatrix {
    int n = 0;
    int64_t nnz = 0;
    std::vector<int> indptr;
    std::vector<long long> indptr64;
    std::vector<int> indices;
    std::vector<double> values;
};

class FastGzReader {
    gzFile gz_ = nullptr;
    static constexpr size_t BUF_SZ = 1 << 20; // 1 MB
    std::vector<char> buf_;
    size_t pos_ = 0, end_ = 0;

    bool refill() {
        pos_ = 0;
        int r = gzread(gz_, buf_.data(), (unsigned)BUF_SZ);
        if (r <= 0) {
            end_ = 0;
            return false;
        }
        end_ = (size_t)r;
        return true;
    }

public:
    explicit FastGzReader(const std::string& path) : buf_(BUF_SZ) {
        gz_ = gzopen(path.c_str(), "rb");
        if (!gz_) throw std::runtime_error("Failed to open " + path);
        gzbuffer(gz_, 1 << 20);
    }
    ~FastGzReader() {
        if (gz_) gzclose(gz_);
    }

    inline int nextChar() {
        if (pos_ >= end_ && !refill()) return EOF;
        return (unsigned char)buf_[pos_++];
    }

    bool readLine(std::string& out) {
        out.clear();
        int c;
        while ((c = nextChar()) != EOF) {
            if (c == '\n') return true;
            if (c != '\r') out.push_back((char)c);
        }
        return !out.empty();
    }

    inline bool readInt(int& val) {
        int c = nextChar();
        while (c != EOF && c <= ' ') c = nextChar();
        if (c == EOF) return false;
        int sign = 1;
        if (c == '-') { sign = -1; c = nextChar(); }
        else if (c == '+') { c = nextChar(); }
        int v = 0;
        while ((unsigned)(c - '0') < 10u) {
            v = v * 10 + (c - '0');
            c = nextChar();
        }
        val = v * sign;
        return true;
    }

    inline bool readDouble(double& val) {
        int c = nextChar();
        while (c != EOF && c <= ' ') c = nextChar();
        if (c == EOF) return false;
        char tmp[64];
        int len = 0;
        while (c > ' ' && len < 63) {
            tmp[len++] = (char)c;
            c = nextChar();
        }
        tmp[len] = '\0';
        char* endp = nullptr;
        val = std::strtod(tmp, &endp);
        return true;
    }
};

inline SymCsrMatrix ReadSymmetricMtxGzToUpperCsr(const std::string& path) {
    FastGzReader reader(path);
    std::string line;
    if (!reader.readLine(line)) throw std::runtime_error("Empty mtx: " + path);
    bool isPattern = (line.find("pattern") != std::string::npos);

    while (reader.readLine(line)) {
        size_t p = 0;
        while (p < line.size() && std::isspace((unsigned char)line[p])) ++p;
        if (p < line.size() && line[p] != '%') break;
    }

    int nrows = 0, ncols = 0;
    long long nnz = 0;
    if (std::sscanf(line.c_str(), "%d %d %lld", &nrows, &ncols, &nnz) != 3) {
        throw std::runtime_error("Invalid header dims in " + path);
    }

    std::vector<int> rows(nnz), cols(nnz);
    std::vector<double> vals(nnz, 1.0);
    std::vector<long long> rowCounts(nrows + 1, 0);

    for (long long k = 0; k < nnz; ++k) {
        int r = 0, c = 0;
        reader.readInt(r);
        reader.readInt(c);
        double v = 1.0;
        if (!isPattern) reader.readDouble(v);
        --r; --c;
        if (r > c) std::swap(r, c); // upper triangular: r <= c
        rows[k] = r;
        cols[k] = c;
        vals[k] = v;
        rowCounts[r + 1]++;
    }

    for (int i = 0; i < nrows; ++i) rowCounts[i + 1] += rowCounts[i];

    SymCsrMatrix mat;
    mat.n = nrows;
    mat.nnz = nnz;
    mat.indices.resize(nnz);
    mat.values.resize(nnz);
    std::vector<long long> cur = rowCounts;

    for (long long k = 0; k < nnz; ++k) {
        long long dst = cur[rows[k]]++;
        mat.indices[dst] = cols[k];
        mat.values[dst] = vals[k];
    }

    // Release temporary COO arrays early
    std::vector<int>().swap(rows);
    std::vector<int>().swap(cols);
    std::vector<double>().swap(vals);

    // Sort each row by column index (and merge duplicates if any)
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int i = 0; i < nrows; ++i) {
        long long beg = rowCounts[i], end = rowCounts[i + 1];
        int len = (int)(end - beg);
        if (len <= 1) continue;
        // Simple insertion sort for small rows, std::sort via index otherwise
        if (len <= 32) {
            for (long long a = beg + 1; a < end; ++a) {
                int keyC = mat.indices[a];
                double keyV = mat.values[a];
                long long b = a - 1;
                while (b >= beg && mat.indices[b] > keyC) {
                    mat.indices[b + 1] = mat.indices[b];
                    mat.values[b + 1] = mat.values[b];
                    --b;
                }
                mat.indices[b + 1] = keyC;
                mat.values[b + 1] = keyV;
            }
        } else {
            std::vector<std::pair<int, double>> tmp(len);
            for (int t = 0; t < len; ++t) tmp[t] = {mat.indices[beg + t], mat.values[beg + t]};
            std::sort(tmp.begin(), tmp.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            for (int t = 0; t < len; ++t) {
                mat.indices[beg + t] = tmp[t].first;
                mat.values[beg + t] = tmp[t].second;
            }
        }
    }

    mat.indptr64 = std::move(rowCounts);
    if (nnz <= 2147483647LL) {
        mat.indptr.resize(nrows + 1);
        for (int i = 0; i <= nrows; ++i) mat.indptr[i] = (int)mat.indptr64[i];
    }
    return mat;
}
