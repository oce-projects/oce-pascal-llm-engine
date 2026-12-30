// safet.hpp: the tensors of a folder of .safetensors files, mapped in memory. No library: the header is a flat JSON of names.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ocr {
struct Tensor {
    const uint8_t* p = nullptr;
    size_t bytes = 0;
    std::vector<int64_t> shape;
    std::string type;
    size_t count() const { size_t n = 1; for (auto s : shape) n *= s; return n; }
};
struct Folder {
    std::map<std::string, Tensor> t;
    explicit Folder(const std::string& dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) throw std::runtime_error("no folder " + dir);
        std::vector<std::string> f;
        for (dirent* e; (e = readdir(d));) { std::string s = e->d_name; if (s.size() > 12 && s.substr(s.size() - 12) == ".safetensors") f.push_back(dir + "/" + s); }
        closedir(d);
        if (f.empty()) throw std::runtime_error("no .safetensors in " + dir);
        for (auto& s : f) open_one(s);
    }
    const Tensor& operator[](const std::string& n) const {
        auto i = t.find(n);
        if (i == t.end()) throw std::runtime_error("the model has no tensor " + n);
        return i->second;
    }
private:
    void open_one(const std::string& f) {
        const int h = open(f.c_str(), O_RDONLY);
        struct stat st;
        if (h < 0 || fstat(h, &st)) throw std::runtime_error("cannot read " + f);
        const uint8_t* m = (const uint8_t*) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, h, 0);
        close(h);
        if (m == MAP_FAILED) throw std::runtime_error("cannot map " + f);
        uint64_t n; memcpy(&n, m, 8);
        if (n + 8 > (uint64_t) st.st_size) throw std::runtime_error("bad header in " + f);
        const std::string j((const char*) m + 8, n);
        const uint8_t* data = m + 8 + n;
        size_t i = 1;
        while (i < j.size()) {   // "name":{"dtype":"BF16","shape":[..],"data_offsets":[a,b]}
            const size_t a = j.find('"', i); if (a == std::string::npos) break;
            const size_t b = j.find('"', a + 1), o = j.find('{', b), e = j.find('}', o);
            if (o == std::string::npos || e == std::string::npos) break;
            const std::string name = j.substr(a + 1, b - a - 1), body = j.substr(o, e - o);
            i = e + 1;
            if (name == "__metadata__") continue;
            Tensor x;
            size_t q = body.find("\"dtype\""); q = body.find('"', body.find(':', q)); x.type = body.substr(q + 1, body.find('"', q + 1) - q - 1);
            auto list = [&](const char* k) { std::vector<int64_t> v; size_t p = body.find('[', body.find(k)) + 1; while (body[p] != ']') { v.push_back(strtoll(&body[p], nullptr, 10)); while (body[p] != ',' && body[p] != ']') ++p; if (body[p] == ',') ++p; } return v; };
            x.shape = list("\"shape\"");
            const auto w = list("\"data_offsets\"");
            x.p = data + w[0], x.bytes = w[1] - w[0];
            t[name] = x;
        }
    }
};
inline float bf(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; memcpy(&f, &u, 4); return f; }
}  // namespace ocr
