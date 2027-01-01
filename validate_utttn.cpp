#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint16_t WIN3_MASKS[8] = {
    0x007, 0x038, 0x1C0,
    0x049, 0x092, 0x124,
    0x111, 0x054
};

struct LineTable {
    int n = 0;
    int d = 0;
    int total_macros = 0;
    std::vector<std::vector<int>> mini_lines;
    std::vector<std::vector<int>> macro_lines;
};

std::mutex g_cache_mutex;
std::map<std::pair<int, int>, std::shared_ptr<const LineTable>> g_line_cache;

std::vector<std::vector<int>> build_hypercube_lines(int n, int dim) {
    std::vector<std::vector<int>> lines;
    std::vector<int> strides(dim, 1);
    for (int i = dim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * n;
    }

    int total_dirs = 1;
    for (int i = 0; i < dim; ++i) total_dirs *= 3;

    std::vector<int> dir(dim);
    std::vector<int> free_axes;
    std::vector<int> start(dim);

    for (int code = 0; code < total_dirs; ++code) {
        int tmp = code;
        int first_nz = 0;
        for (int i = dim - 1; i >= 0; --i) {
            dir[i] = (tmp % 3) - 1;
            tmp /= 3;
        }
        for (int i = 0; i < dim; ++i) {
            if (dir[i] != 0) {
                first_nz = dir[i];
                break;
            }
        }
        if (first_nz != 1) continue; // skip zero vector and reverse duplicates

        free_axes.clear();
        for (int i = 0; i < dim; ++i) {
            if (dir[i] == 0) {
                free_axes.push_back(i);
                start[i] = 0;
            } else if (dir[i] == 1) {
                start[i] = 0;
            } else {
                start[i] = n - 1;
            }
        }

        int free_combos = 1;
        for (size_t i = 0; i < free_axes.size(); ++i) free_combos *= n;

        for (int fc = 0; fc < free_combos; ++fc) {
            int ftmp = fc;
            for (int i = static_cast<int>(free_axes.size()) - 1; i >= 0; --i) {
                start[free_axes[i]] = ftmp % n;
                ftmp /= n;
            }
            std::vector<int> line;
            line.reserve(n);
            for (int step = 0; step < n; ++step) {
                int idx = 0;
                for (int ax = 0; ax < dim; ++ax) {
                    idx += (start[ax] + step * dir[ax]) * strides[ax];
                }
                line.push_back(idx);
            }
            lines.push_back(std::move(line));
        }
    }
    return lines;
}

std::shared_ptr<const LineTable> get_line_table(int n, int d) {
    auto key = std::make_pair(n, d);
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        auto it = g_line_cache.find(key);
        if (it != g_line_cache.end()) return it->second;
    }

    auto tbl = std::make_shared<LineTable>();
    tbl->n = n;
    tbl->d = d;
    int tm = 1;
    for (int i = 0; i < d; ++i) tm *= n;
    tbl->total_macros = tm;
    tbl->mini_lines = build_hypercube_lines(n, 2);
    tbl->macro_lines = (d == 2) ? tbl->mini_lines : build_hypercube_lines(n, d);

    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        auto [it, inserted] = g_line_cache.emplace(key, tbl);
        return it->second;
    }
}

inline int exact_isqrt(int x) {
    if (x < 4) return -1;
    int r = 2;
    while (r * r < x) ++r;
    return (r * r == x) ? r : -1;
}

inline int exact_log_base(int val, int base) {
    if (val < 1 || base < 2) return -1;
    int exp = 0;
    while (val > 1) {
        if (val % base != 0) return -1;
        val /= base;
        ++exp;
    }
    return exp;
}

inline bool parse_positive_int(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    int64_t v = 0;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
        if (v > 1000000000LL) return false;
    }
    if (v <= 0) return false;
    out = static_cast<int>(v);
    return true;
}

struct ValidationResult {
    bool ok = true;
    const char* reason = "";
};

inline ValidationResult fail(const char* msg) {
    return {false, msg};
}

ValidationResult validate_3x3(
    std::string_view board_sv,
    char active_side,
    bool has_star,
    int target,
    int fullmove,
    bool disallow_terminal
) {
    uint16_t mb_x[9] = {};
    uint16_t mb_o[9] = {};
    int x_count = 0;
    int o_count = 0;
    uint16_t x_local_cells = 0;
    uint16_t o_local_cells = 0;

    int row = 0;
    int col = 0;
    size_t i = 0;
    const size_t len = board_sv.size();

    while (i < len) {
        char ch = board_sv[i];
        if (ch == '/') {
            if (col != 9) return fail("row does not have 9 cells");
            ++row;
            if (row >= 9) return fail("more than 9 rows in 3x3 board");
            col = 0;
            ++i;
            continue;
        }
        if (ch == 'X' || ch == 'O') {
            if (col >= 9) return fail("row exceeds 9 cells");
            int m = (row / 3) * 3 + (col / 3);
            int c = (row % 3) * 3 + (col % 3);
            uint16_t bit = static_cast<uint16_t>(1u << c);
            if (ch == 'X') {
                mb_x[m] |= bit;
                x_local_cells |= bit;
                ++x_count;
            } else {
                mb_o[m] |= bit;
                o_local_cells |= bit;
                ++o_count;
            }
            ++col;
            ++i;
        } else if (ch >= '1' && ch <= '9') {
            int run = 0;
            while (i < len && board_sv[i] >= '0' && board_sv[i] <= '9') {
                run = run * 10 + (board_sv[i] - '0');
                if (run > 9) return fail("empty run exceeds row width 9");
                ++i;
            }
            col += run;
            if (col > 9) return fail("row exceeds 9 cells");
        } else {
            return fail("invalid character in board state");
        }
    }

    if (row != 8 || col != 9) return fail("incomplete 3x3 board (expected 9 rows of 9 cells)");

    if (has_star) {
        if (active_side == 'x') {
            if (x_count != o_count + 1) return fail("stone parity mismatch for x*");
        } else {
            if (x_count != o_count) return fail("stone parity mismatch for o*");
        }
    } else {
        if (active_side == 'x') {
            if (x_count != o_count) return fail("stone parity mismatch for x to move");
        } else {
            if (x_count != o_count + 1) return fail("stone parity mismatch for o to move");
        }
    }

    int expected_fullmove = o_count + 1;
    if (fullmove != expected_fullmove) {
        return fail("fullmove number does not match stone count");
    }

    uint16_t macro_x = 0;
    uint16_t macro_o = 0;
    uint16_t macro_closed = 0;

    for (int m = 0; m < 9; ++m) {
        uint16_t x_common = 0x1FF;
        uint16_t o_common = 0x1FF;
        bool x_win = false;
        bool o_win = false;

        for (uint16_t mask : WIN3_MASKS) {
            if ((mb_x[m] & mask) == mask) {
                x_win = true;
                x_common &= mask;
            }
            if ((mb_o[m] & mask) == mask) {
                o_win = true;
                o_common &= mask;
            }
        }

        if (x_win && o_win) return fail("miniboard won by both X and O");
        if (x_win && x_common == 0) return fail("miniboard has disjoint winning lines for X");
        if (o_win && o_common == 0) return fail("miniboard has disjoint winning lines for O");

        uint16_t mbit = static_cast<uint16_t>(1u << m);
        if (x_win) {
            macro_x |= mbit;
            macro_closed |= mbit;
        } else if (o_win) {
            macro_o |= mbit;
            macro_closed |= mbit;
        } else if ((mb_x[m] | mb_o[m]) == 0x1FF) {
            macro_closed |= mbit;
        }
    }

    uint16_t gx_common = 0x1FF;
    uint16_t go_common = 0x1FF;
    bool gx_win = false;
    bool go_win = false;
    for (uint16_t mask : WIN3_MASKS) {
        if ((macro_x & mask) == mask) {
            gx_win = true;
            gx_common &= mask;
        }
        if ((macro_o & mask) == mask) {
            go_win = true;
            go_common &= mask;
        }
    }

    if (gx_win && go_win) return fail("macro-board won by both X and O");
    if (gx_win && gx_common == 0) return fail("macro-board has disjoint winning lines for X");
    if (go_win && go_common == 0) return fail("macro-board has disjoint winning lines for O");

    bool is_draw = !gx_win && !go_win && (macro_closed == 0x1FF);
    bool is_over = gx_win || go_win || is_draw;

    if (is_over) {
        if (disallow_terminal) return fail("terminal (finished) position disallowed");
        if (target != 0) return fail("finished game must have '-' target");
        if (gx_win && !(has_star && active_side == 'x')) return fail("X won but active player is not x*");
        if (go_win && !(has_star && active_side == 'o')) return fail("O won but active player is not o*");
        if (is_draw && has_star) return fail("drawn game must not have '*' on active player");
        return {true, ""};
    }

    if (has_star) return fail("active player has '*' but game is not won");

    if (target == 0) {
        if (x_count + o_count > 0 && macro_closed == 0) {
            return fail("free move '-' with stones on board and no completed miniboard");
        }
    } else {
        if (target < 1 || target > 9) return fail("target miniboard out of range (1..9)");
        if (x_count + o_count == 0) return fail("empty board must have '-' target");
        if (macro_closed & (1u << (target - 1))) return fail("target miniboard is already completed");
        uint16_t prev_local = (active_side == 'x') ? o_local_cells : x_local_cells;
        if ((prev_local & (1u << (target - 1))) == 0) {
            return fail("previous player has no stone matching target miniboard");
        }
    }

    return {true, ""};
}

ValidationResult validate_generic(
    std::string_view board_sv,
    char active_side,
    bool has_star,
    int target,
    int fullmove,
    bool disallow_terminal
) {
    std::vector<std::string_view> layers;
    size_t pos = 0;
    while (pos <= board_sv.size()) {
        size_t sep = board_sv.find('|', pos);
        if (sep == std::string_view::npos) {
            layers.push_back(board_sv.substr(pos));
            break;
        }
        layers.push_back(board_sv.substr(pos, sep - pos));
        pos = sep + 1;
    }

    if (layers.empty()) return fail("empty board state");

    int rows_per_layer = 1;
    for (char ch : layers[0]) {
        if (ch == '/') ++rows_per_layer;
    }
    int n = exact_isqrt(rows_per_layer);
    if (n < 2) return fail("rows per layer is not a valid square N^2 (N >= 2)");

    int num_layers = static_cast<int>(layers.size());
    int extra_dims = exact_log_base(num_layers, n);
    if (extra_dims < 0) return fail("layer count is not a power of N");
    int dim = 2 + extra_dims;

    int n2 = n * n;
    int total_macros = num_layers * n2;

    std::vector<uint8_t> cells(static_cast<size_t>(total_macros) * n2, 0);
    std::vector<uint8_t> x_local_present(n2, 0);
    std::vector<uint8_t> o_local_present(n2, 0);
    int x_count = 0;
    int o_count = 0;

    for (int l = 0; l < num_layers; ++l) {
        std::string_view lsv = layers[l];
        int row = 0;
        int col = 0;
        size_t i = 0;
        const size_t len = lsv.size();

        while (i < len) {
            char ch = lsv[i];
            if (ch == '/') {
                if (col != n2) return fail("row width does not equal N^2");
                ++row;
                if (row >= n2) return fail("layer has more than N^2 rows");
                col = 0;
                ++i;
                continue;
            }
            if (ch == 'X' || ch == 'O') {
                if (col >= n2) return fail("row exceeds N^2 cells");
                int m = l * n2 + (row / n) * n + (col / n);
                int c = (row % n) * n + (col % n);
                if (ch == 'X') {
                    cells[static_cast<size_t>(m) * n2 + c] = 1;
                    x_local_present[c] = 1;
                    ++x_count;
                } else {
                    cells[static_cast<size_t>(m) * n2 + c] = 2;
                    o_local_present[c] = 1;
                    ++o_count;
                }
                ++col;
                ++i;
            } else if (ch >= '1' && ch <= '9') {
                int run = 0;
                while (i < len && lsv[i] >= '0' && lsv[i] <= '9') {
                    run = run * 10 + (lsv[i] - '0');
                    if (run > n2) return fail("empty run exceeds row width N^2");
                    ++i;
                }
                col += run;
                if (col > n2) return fail("row exceeds N^2 cells");
            } else {
                return fail("invalid character in board state");
            }
        }
        if (row != n2 - 1 || col != n2) {
            return fail("incomplete layer (expected N^2 rows of N^2 cells)");
        }
    }

    if (has_star) {
        if (active_side == 'x') {
            if (x_count != o_count + 1) return fail("stone parity mismatch for x*");
        } else {
            if (x_count != o_count) return fail("stone parity mismatch for o*");
        }
    } else {
        if (active_side == 'x') {
            if (x_count != o_count) return fail("stone parity mismatch for x to move");
        } else {
            if (x_count != o_count + 1) return fail("stone parity mismatch for o to move");
        }
    }

    if (fullmove != o_count + 1) {
        return fail("fullmove number does not match stone count");
    }

    auto tbl = get_line_table(n, dim);

    std::vector<uint8_t> macro_state(total_macros, 0);
    int closed_count = 0;
    std::vector<int> x_hit_count(n2);
    std::vector<int> o_hit_count(n2);

    for (int m = 0; m < total_macros; ++m) {
        const uint8_t* mb = &cells[static_cast<size_t>(m) * n2];
        int x_lines = 0;
        int o_lines = 0;
        std::fill(x_hit_count.begin(), x_hit_count.end(), 0);
        std::fill(o_hit_count.begin(), o_hit_count.end(), 0);

        for (const auto& line : tbl->mini_lines) {
            uint8_t first = mb[line[0]];
            if (first == 0) continue;
            bool all_same = true;
            for (int k = 1; k < n; ++k) {
                if (mb[line[k]] != first) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                if (first == 1) {
                    ++x_lines;
                    for (int idx : line) ++x_hit_count[idx];
                } else {
                    ++o_lines;
                    for (int idx : line) ++o_hit_count[idx];
                }
            }
        }

        if (x_lines > 0 && o_lines > 0) return fail("miniboard won by both X and O");
        if (x_lines > 1) {
            bool has_common = false;
            for (int c = 0; c < n2; ++c) {
                if (x_hit_count[c] == x_lines) { has_common = true; break; }
            }
            if (!has_common) return fail("miniboard has disjoint winning lines for X");
        }
        if (o_lines > 1) {
            bool has_common = false;
            for (int c = 0; c < n2; ++c) {
                if (o_hit_count[c] == o_lines) { has_common = true; break; }
            }
            if (!has_common) return fail("miniboard has disjoint winning lines for O");
        }

        if (x_lines > 0) {
            macro_state[m] = 1;
            ++closed_count;
        } else if (o_lines > 0) {
            macro_state[m] = 2;
            ++closed_count;
        } else {
            bool full = true;
            for (int c = 0; c < n2; ++c) {
                if (mb[c] == 0) { full = false; break; }
            }
            if (full) {
                macro_state[m] = 3;
                ++closed_count;
            }
        }
    }

    int gx_lines = 0;
    int go_lines = 0;
    std::vector<int> gx_hit(total_macros, 0);
    std::vector<int> go_hit(total_macros, 0);

    for (const auto& line : tbl->macro_lines) {
        uint8_t first = macro_state[line[0]];
        if (first != 1 && first != 2) continue;
        bool all_same = true;
        for (int k = 1; k < n; ++k) {
            if (macro_state[line[k]] != first) {
                all_same = false;
                break;
            }
        }
        if (all_same) {
            if (first == 1) {
                ++gx_lines;
                for (int idx : line) ++gx_hit[idx];
            } else {
                ++go_lines;
                for (int idx : line) ++go_hit[idx];
            }
        }
    }

    if (gx_lines > 0 && go_lines > 0) return fail("macro-board won by both X and O");
    if (gx_lines > 1) {
        bool has_common = false;
        for (int m = 0; m < total_macros; ++m) {
            if (gx_hit[m] == gx_lines) { has_common = true; break; }
        }
        if (!has_common) return fail("macro-board has disjoint winning lines for X");
    }
    if (go_lines > 1) {
        bool has_common = false;
        for (int m = 0; m < total_macros; ++m) {
            if (go_hit[m] == go_lines) { has_common = true; break; }
        }
        if (!has_common) return fail("macro-board has disjoint winning lines for O");
    }

    bool gx_win = gx_lines > 0;
    bool go_win = go_lines > 0;
    bool is_draw = !gx_win && !go_win && (closed_count == total_macros);
    bool is_over = gx_win || go_win || is_draw;

    if (is_over) {
        if (disallow_terminal) return fail("terminal (finished) position disallowed");
        if (target != 0) return fail("finished game must have '-' target");
        if (gx_win && !(has_star && active_side == 'x')) return fail("X won but active player is not x*");
        if (go_win && !(has_star && active_side == 'o')) return fail("O won but active player is not o*");
        if (is_draw && has_star) return fail("drawn game must not have '*' on active player");
        return {true, ""};
    }

    if (has_star) return fail("active player has '*' but game is not won");

    if (target == 0) {
        if (x_count + o_count > 0 && closed_count == 0) {
            return fail("free move '-' with stones on board and no completed miniboard");
        }
    } else {
        if (target < 1 || target > total_macros) return fail("target miniboard out of range");
        if (x_count + o_count == 0) return fail("empty board must have '-' target");
        if (macro_state[target - 1] != 0) return fail("target miniboard is already completed");
        if (dim == 2) {
            const auto& prev_local = (active_side == 'x') ? o_local_present : x_local_present;
            if (!prev_local[target - 1]) {
                return fail("previous player has no stone matching target miniboard");
            }
        }
    }

    return {true, ""};
}

ValidationResult validate_utttn_line(std::string_view line, bool disallow_terminal) {
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r'))
        line.remove_prefix(1);
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r'))
        line.remove_suffix(1);

    if (line.empty() || line.front() == '#') return {true, ""};

    std::string_view tok[4];
    size_t pos = 0;
    for (int t = 0; t < 4; ++t) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size()) return fail("fewer than 4 UTTTN fields");
        size_t start = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') ++pos;
        tok[t] = line.substr(start, pos - start);
    }

    std::string_view p = tok[1];
    char active_side = 0;
    bool has_star = false;
    if (p.size() == 1 && (p[0] == 'x' || p[0] == 'o')) {
        active_side = p[0];
    } else if (p.size() == 2 && (p[0] == 'x' || p[0] == 'o') && p[1] == '*') {
        active_side = p[0];
        has_star = true;
    } else {
        return fail("invalid active player (expected x, o, x*, or o*)");
    }

    int target = 0;
    if (tok[2] != "-") {
        if (!parse_positive_int(tok[2], target)) {
            return fail("invalid target miniboard");
        }
    }

    int fullmove = 0;
    if (!parse_positive_int(tok[3], fullmove)) {
        return fail("invalid fullmove number");
    }

    std::string_view board = tok[0];
    if (board.find('|') == std::string_view::npos) {
        int slashes = 0;
        for (char ch : board) {
            if (ch == '/') ++slashes;
        }
        if (slashes == 8) {
            return validate_3x3(board, active_side, has_star, target, fullmove, disallow_terminal);
        }
    }

    return validate_generic(board, active_side, has_star, target, fullmove, disallow_terminal);
}

struct ErrorEntry {
    size_t line_no;
    std::string reason;
    std::string text;
};

struct FileReport {
    fs::path path;
    size_t total_positions = 0;
    size_t invalid_positions = 0;
    std::vector<ErrorEntry> sample_errors;
    double elapsed_ms = 0.0;
};

FileReport validate_file(const fs::path& path, int threads, size_t max_errors, bool disallow_terminal) {
    auto t0 = std::chrono::steady_clock::now();
    FileReport rep;
    rep.path = path;

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        rep.invalid_positions = 1;
        rep.sample_errors.push_back({0, "failed to open file", ""});
        return rep;
    }
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !in.read(buf.data(), sz)) {
        rep.invalid_positions = 1;
        rep.sample_errors.push_back({0, "failed to read file", ""});
        return rep;
    }

    std::vector<std::pair<size_t, std::string_view>> lines;
    lines.reserve(static_cast<size_t>(sz / 30) + 16);
    size_t line_no = 0;
    size_t start = 0;
    const size_t n = buf.size();
    while (start < n) {
        size_t end = buf.find('\n', start);
        if (end == std::string::npos) end = n;
        ++line_no;
        std::string_view sv(buf.data() + start, end - start);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r'))
            sv.remove_prefix(1);
        if (!sv.empty() && sv.front() != '#') {
            lines.emplace_back(line_no, sv);
        }
        start = end + 1;
    }

    rep.total_positions = lines.size();
    int worker_count = std::max(1, std::min<int>(threads, static_cast<int>(lines.size() / 2048) + 1));

    if (worker_count == 1) {
        for (const auto& [lno, sv] : lines) {
            auto r = validate_utttn_line(sv, disallow_terminal);
            if (!r.ok) {
                ++rep.invalid_positions;
                if (rep.sample_errors.size() < max_errors) {
                    rep.sample_errors.push_back({lno, r.reason, std::string(sv)});
                }
            }
        }
    } else {
        std::vector<std::thread> pool;
        std::vector<size_t> inv_counts(worker_count, 0);
        std::vector<std::vector<ErrorEntry>> local_errs(worker_count);
        size_t chunk = (lines.size() + worker_count - 1) / worker_count;

        for (int w = 0; w < worker_count; ++w) {
            size_t beg = static_cast<size_t>(w) * chunk;
            size_t fin = std::min(lines.size(), beg + chunk);
            pool.emplace_back([&, w, beg, fin]() {
                for (size_t idx = beg; idx < fin; ++idx) {
                    const auto& [lno, sv] = lines[idx];
                    auto r = validate_utttn_line(sv, disallow_terminal);
                    if (!r.ok) {
                        ++inv_counts[w];
                        if (local_errs[w].size() < max_errors) {
                            local_errs[w].push_back({lno, r.reason, std::string(sv)});
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        for (int w = 0; w < worker_count; ++w) {
            rep.invalid_positions += inv_counts[w];
            for (auto& e : local_errs[w]) {
                if (rep.sample_errors.size() < max_errors) {
                    rep.sample_errors.push_back(std::move(e));
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

void collect_utttn_files(const fs::path& root, std::vector<fs::path>& out) {
    if (fs::is_regular_file(root)) {
        if (root.extension() == ".utttn") out.push_back(root);
        return;
    }
    if (!fs::is_directory(root)) return;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) continue;
        const auto& p = it->path();
        if (it->is_directory(ec)) {
            auto name = p.filename().string();
            if (!name.empty() && name[0] == '.') {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (it->is_regular_file(ec) && p.extension() == ".utttn") {
            out.push_back(p);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 4;
    size_t max_errors = 10;
    bool disallow_terminal = false;
    std::vector<fs::path> inputs;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if ((arg == "-j" || arg == "--threads") && i + 1 < argc) {
            threads = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--max-errors" && i + 1 < argc) {
            max_errors = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--no-terminal") {
            disallow_terminal = true;
        } else if (arg == "-h" || arg == "--help") {
            std::cout
                << "Usage: validate_utttn [files_or_dirs...] [--threads N] [--max-errors N] [--no-terminal]\n"
                << "  Scans current directory recursively for .utttn files if no paths are given.\n";
            return 0;
        } else {
            inputs.emplace_back(arg);
        }
    }

    if (inputs.empty()) inputs.emplace_back(".");

    std::vector<fs::path> files;
    for (const auto& inp : inputs) collect_utttn_files(inp, files);
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());

    if (files.empty()) {
        std::cout << "No .utttn files found.\n";
        return 0;
    }

    size_t grand_total = 0;
    size_t grand_invalid = 0;

    for (const auto& fp : files) {
        FileReport rep = validate_file(fp, threads, max_errors, disallow_terminal);
        grand_total += rep.total_positions;
        grand_invalid += rep.invalid_positions;

        double rate = (rep.elapsed_ms > 0.0) ? (rep.total_positions / (rep.elapsed_ms / 1000.0)) : 0.0;
        std::cout << (rep.invalid_positions == 0 ? "[OK]   " : "[FAIL] ")
                  << rep.path.string() << " | "
                  << rep.total_positions << " positions, "
                  << rep.invalid_positions << " illegal ("
                  << rep.elapsed_ms << " ms, "
                  << static_cast<uint64_t>(rate) << " pos/s)\n";

        for (const auto& err : rep.sample_errors) {
            std::cout << "  line " << err.line_no << ": " << err.reason << "\n"
                      << "    " << err.text << "\n";
        }
        if (rep.invalid_positions > rep.sample_errors.size()) {
            std::cout << "  ... and " << (rep.invalid_positions - rep.sample_errors.size()) << " more\n";
        }
    }

    std::cout << "Summary: " << files.size() << " file(s), "
              << grand_total << " positions, "
              << grand_invalid << " illegal.\n";
    return (grand_invalid == 0) ? 0 : 1;
}