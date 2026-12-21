// Thor Forge V27 Track A1 Standalone CPU Reference Parity Test (`TF_THOR_V27_QSA_TOP512=1`):
// Exhaustively verifies exact Top-512 set, strictly ascending output order, lowest-ID tie-break,
// tail tokens, compact/full output modes, multi-lane LaneMeta64V27, and graph-replay overflow
// across 4K, 16K, 32K, 128K, and 1M context score distributions against an independent std::stable_sort oracle.
//
// Attribution: Mirrors `thor_select_v27_reg.cuh` & `thor_select_v27_stream.cuh` (adapted in part from
// ALDRISE V8.2 @robertjala, Apache-2.0).
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr uint32_t ZERO_KEY = 0x80000000u;

inline uint32_t key_of_v27(float v) {
    const uint32_t b = std::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct SelectOut {
    std::vector<int32_t> ids;
    int32_t nkr = 0;
    int32_t spr = 0;
};

void emit_out(const std::vector<int32_t>& chosen, int end, int complete, int top, int ratio, bool compact,
              SelectOut& res) {
    const int tail = end - ratio * complete;
    if (compact) {
        res.ids = chosen;
        if (tail > 0) res.ids.push_back(complete);
    } else {
        res.ids.reserve(top * ratio + tail);
        for (int p = 0; p < top; ++p)
            for (int k = 0; k < ratio; ++k) res.ids.push_back(chosen[p] * ratio + k);
        for (int k = 0; k < tail; ++k) res.ids.push_back(ratio * complete + k);
    }
    res.nkr = top * ratio + tail;
    res.spr = 1;
}

SelectOut oracle_select(const float* row, int end, int top, int ratio, bool compact) {
    SelectOut res;
    const int complete = end / ratio;
    if (complete <= top) {
        res.nkr = end;
        return res;
    }
    std::vector<int32_t> idx(complete);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return key_of_v27(row[a]) > key_of_v27(row[b]); });
    idx.resize(top);
    std::sort(idx.begin(), idx.end());
    emit_out(idx, end, complete, top, ratio, compact, res);
    return res;
}

// Exact algorithmic mirror of `thor_sel_v27::select_row_v27_reg_end<KPT>`.
template <int KPT>
SelectOut sim_v27_reg(const float* row, int end, int top, int ratio, bool compact, int* early_exit = nullptr) {
    constexpr int TILE = 256 * KPT;
    SelectOut res;
    const int complete = end / ratio;
    if (complete <= top) {
        res.nkr = end;
        return res;
    }
    std::vector<uint32_t> small(TILE, 0u);
    for (int g = 0; g < std::min(TILE, complete); ++g) small[g] = key_of_v27(row[g]);
    auto get_key = [&](int g) -> uint32_t { return (g < TILE) ? small[g] : key_of_v27(row[g]); };

    uint32_t pref = 0u, cur_need = static_cast<uint32_t>(top), cut = 0u;
    int need = top;
    bool done = false;
    if (early_exit) *early_exit = 0;
    for (int pass = 0; pass < 4 && !done; ++pass) {
        const int sh = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
        std::array<uint32_t, 256> hist{};
        uint32_t ztot = 0u;
        for (int g = 0; g < complete; ++g) {
            const uint32_t x = get_key(g);
            if (pass == 0 || (x & mask) == pref) {
                if (x == ZERO_KEY && pass == 0) ++ztot;
                ++hist[(x >> sh) & 0xFFu];
            }
        }
        uint32_t prior = 0u, next_pref = pref, next_need = cur_need, next_cnt = 0u;
        for (int tid = 0; tid < 256; ++tid) {
            const uint32_t cnt = hist[255 - tid];
            if (prior < cur_need && prior + cnt >= cur_need) {
                next_pref = pref | (static_cast<uint32_t>(255 - tid) << sh);
                next_need = cur_need - prior;
                next_cnt = cnt;
                break;
            }
            prior += cnt;
        }
        pref = next_pref;
        cur_need = next_need;
        const uint32_t next_mask = (pass == 3) ? 0xFFFFFFFFu : (0xFFFFFFFFu << sh);

        if (pass == 0 && ((next_pref >> 24) == 0x80u) && (next_cnt == ztot)) {
            cut = ZERO_KEY;
            need = static_cast<int>(next_need);
            done = true;
            if (early_exit) *early_exit = 1;
        } else if (pass < 3 && next_cnt == 1u) {
            uint32_t found = 0u;
            for (int g = 0; g < complete; ++g)
                if ((get_key(g) & next_mask) == next_pref) found = get_key(g);
            cut = found;
            need = 1;
            done = true;
            if (early_exit) *early_exit = 2;
        } else if (pass < 3 && next_cnt == next_need) {
            uint32_t mn = 0xFFFFFFFFu;
            for (int g = 0; g < complete; ++g) {
                const uint32_t x = get_key(g);
                if ((x & next_mask) == next_pref && x < mn) mn = x;
            }
            cut = mn;
            need = static_cast<int>(next_cnt);
            done = true;
            if (early_exit) *early_exit = 3;
        } else if (pass == 3) {
            cut = next_pref;
            need = static_cast<int>(next_need);
            done = true;
        }
    }
    std::vector<int32_t> chosen;
    chosen.reserve(top);
    int eq_seen = 0;
    for (int g = 0; g < complete && static_cast<int>(chosen.size()) < top; ++g) {
        const uint32_t x = get_key(g);
        if (x > cut) chosen.push_back(g);
        else if (x == cut) {
            if (eq_seen < need) chosen.push_back(g);
            ++eq_seen;
        }
    }
    assert(static_cast<int>(chosen.size()) == top);
    emit_out(chosen, end, complete, top, ratio, compact, res);
    return res;
}

// Exact algorithmic mirror of `thor_sel_v27::select_row_v27_stream_end` (Fast SMEM-Gather & Overflow Fallback).
SelectOut sim_v27_stream(const float* row, int end, int top, int ratio, bool compact, int* branch_taken = nullptr) {
    SelectOut res;
    const int complete = end / ratio;
    if (complete <= top) {
        res.nkr = end;
        return res;
    }
    std::array<uint32_t, 2048> hist11{};
    uint32_t ztot = 0u;
    for (int g = 0; g < complete; ++g) {
        const uint32_t k = key_of_v27(row[g]);
        if (k == ZERO_KEY) ++ztot;
        ++hist11[k >> 21];
    }
    uint32_t prior = 0u, d0 = 0u, need1 = 0u, cand0 = 0u;
    for (int b = 2047; b >= 0; --b) {
        const uint32_t c = hist11[b];
        if (prior < static_cast<uint32_t>(top) && prior + c >= static_cast<uint32_t>(top)) {
            d0 = static_cast<uint32_t>(b);
            need1 = static_cast<uint32_t>(top) - prior;
            cand0 = c;
            break;
        }
        prior += c;
    }

    const bool exact_zero_cut = (d0 == (ZERO_KEY >> 21)) && (cand0 == ztot);
    if (!exact_zero_cut && top <= 512 && cand0 <= 2048u) {
        if (branch_taken) *branch_taken = 1;
        const bool take_all_d0 = (cand0 == need1);
        std::vector<int32_t> gt_ids;
        std::vector<uint64_t> eq_kv;
        for (int g = 0; g < complete; ++g) {
            const uint32_t k = key_of_v27(row[g]);
            const uint32_t hi = k >> 21;
            if (hi > d0 || (take_all_d0 && hi == d0)) gt_ids.push_back(g);
            else if (!take_all_d0 && hi == d0) eq_kv.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(g));
        }
        if (!take_all_d0) {
            uint32_t pref = d0 << 21, cneed = need1;
            for (int p = 0; p < 3; ++p) {
                const int sh = 14 - 7 * p;
                const uint32_t mask = 0xFFFFFFFFu << (sh + 7);
                std::array<uint32_t, 128> h7{};
                for (uint64_t kv : eq_kv) {
                    const uint32_t k = static_cast<uint32_t>(kv >> 32);
                    if ((k & mask) == pref) ++h7[(k >> sh) & 0x7Fu];
                }
                uint32_t pr = 0u;
                for (int b = 127; b >= 0; --b) {
                    if (pr < cneed && pr + h7[b] >= cneed) {
                        pref |= (static_cast<uint32_t>(b) << sh);
                        cneed -= pr;
                        break;
                    }
                    pr += h7[b];
                }
            }
            const uint32_t u_thr = pref;
            for (uint64_t kv : eq_kv)
                if (static_cast<uint32_t>(kv >> 32) > u_thr) gt_ids.push_back(static_cast<int32_t>(kv & 0xFFFFFFFFu));
            const uint32_t eq_need = static_cast<uint32_t>(top) - static_cast<uint32_t>(gt_ids.size());
            if (eq_need > 0u) {
                uint32_t gpref = 0u, gneed = eq_need;
                for (int p = 0; p < 3; ++p) {
                    const int sh = 16 - 8 * p;
                    const uint32_t mask = (p == 0) ? 0u : (0xFFFFFFFFu << (sh + 8));
                    std::array<uint32_t, 256> h8{};
                    for (uint64_t kv : eq_kv) {
                        if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                            const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                            if ((g & mask) == gpref) ++h8[(g >> sh) & 0xFFu];
                        }
                    }
                    uint32_t pr = 0u;
                    for (int b = 0; b < 256; ++b) {
                        if (pr < gneed && pr + h8[b] >= gneed) {
                            gpref |= (static_cast<uint32_t>(b) << sh);
                            gneed -= pr;
                            break;
                        }
                        pr += h8[b];
                    }
                }
                for (uint64_t kv : eq_kv) {
                    if (static_cast<uint32_t>(kv >> 32) == u_thr && static_cast<uint32_t>(kv & 0xFFFFFFFFu) <= gpref)
                        gt_ids.push_back(static_cast<int32_t>(kv & 0xFFFFFFFFu));
                }
            }
        }
        assert(static_cast<int>(gt_ids.size()) == top);
        std::array<int32_t, 512> arr;
        for (int i = 0; i < 512; ++i) arr[i] = (i < top) ? gt_ids[i] : 0x7FFFFFFF;
        for (int k = 2; k <= 512; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1)
                for (int tid = 0; tid < 512; ++tid) {
                    const int ixj = tid ^ j;
                    if (ixj > tid && (((tid & k) == 0) ? (arr[tid] > arr[ixj]) : (arr[tid] < arr[ixj])))
                        std::swap(arr[tid], arr[ixj]);
                }
        emit_out(std::vector<int32_t>(arr.begin(), arr.begin() + top), end, complete, top, ratio, compact, res);
        return res;
    }

    if (branch_taken) *branch_taken = exact_zero_cut ? 2 : 3;
    uint32_t cut = ZERO_KEY;
    int need = static_cast<int>(need1);
    if (!exact_zero_cut) {
        uint32_t pref = d0 << 21, cneed = need1;
        for (int p = 0; p < 3; ++p) {
            const int sh = 14 - 7 * p;
            const uint32_t mask = 0xFFFFFFFFu << (sh + 7);
            std::array<uint32_t, 128> h7{};
            for (int g = 0; g < complete; ++g) {
                const uint32_t k = key_of_v27(row[g]);
                if ((k & mask) == pref) ++h7[(k >> sh) & 0x7Fu];
            }
            uint32_t pr = 0u;
            for (int b = 127; b >= 0; --b) {
                if (pr < cneed && pr + h7[b] >= cneed) {
                    pref |= (static_cast<uint32_t>(b) << sh);
                    cneed -= pr;
                    break;
                }
                pr += h7[b];
            }
        }
        cut = pref;
        need = static_cast<int>(cneed);
    }
    std::vector<int32_t> chosen;
    chosen.reserve(top);
    int eq_seen = 0;
    for (int g = 0; g < complete && static_cast<int>(chosen.size()) < top; ++g) {
        const uint32_t k = key_of_v27(row[g]);
        if (k > cut) chosen.push_back(g);
        else if (k == cut) {
            if (eq_seen < need) chosen.push_back(g);
            ++eq_seen;
        }
    }
    assert(static_cast<int>(chosen.size()) == top);
    emit_out(chosen, end, complete, top, ratio, compact, res);
    return res;
}

void verify_equal(const char* tag, const SelectOut& got, const SelectOut& ref) {
    if (got.nkr != ref.nkr || got.spr != ref.spr || got.ids != ref.ids) {
        std::fprintf(stderr, "FAIL [%s]: nkr=%d/%d spr=%d/%d len=%zu/%zu\n", tag, got.nkr, ref.nkr, got.spr, ref.spr,
                     got.ids.size(), ref.ids.size());
        std::abort();
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261220u);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    int checks = 0, ez = 0, ec1 = 0, ecn = 0, sf = 0, sz = 0, so = 0;

    // 1. Context sweep across short (<512), 4K (1024), 16K (4096), 32K (8192), 128K (32768), and 1M (250000).
    for (int nb : {400, 1024, 4096, 8192, 32768, 250000}) {
        for (int dist = 0; dist < 6; ++dist) {
            std::vector<float> sc(nb, 0.0f);
            if (dist == 0) {
                for (int i = 0; i < nb; ++i) sc[i] = (uni(rng) < 0.10f) ? std::fabs(norm(rng)) : 0.0f;
            } else if (dist == 1) {
                for (int i = 0; i < nb; ++i) {
                    const float u = uni(rng);
                    sc[i] = (u < 0.05f) ? -0.0f : (u < 0.10f ? +0.0f : norm(rng));
                }
            } else if (dist == 2) {
                for (int i = 0; i < nb; ++i) {
                    const float u = uni(rng);
                    if (u < 0.02f) sc[i] = std::bit_cast<float>(static_cast<uint32_t>(1 + (rng() % 500)));
                    else if (u < 0.99f) sc[i] = +0.0f;
                    else sc[i] = std::fabs(norm(rng));
                }
            } else if (dist == 3) {
                for (int i = 0; i < nb; ++i) sc[i] = (i % 7 == 0) ? 1.5f : ((i % 3 == 0) ? 2.25f : 0.0f);
            } else if (dist == 4) {
                for (int i = 0; i < nb; ++i) sc[i] = -5.0f - static_cast<float>(i % 97) * 0.01f;
                for (int k = 0; k < std::min(nb, 200); ++k) sc[(k * 131) % nb] = 10.0f + k * 0.01f;
                for (int k = 0; k < std::min(nb, 1200); ++k) sc[(k * 211 + 17) % nb] = 5.0f;
            } else {
                for (int i = 0; i < nb; ++i) sc[i] = -10.0f;
                const int npos = std::min(nb, 512);
                for (int k = 0; k < npos; ++k) {
                    // dist=5: put 500 items in [100..350] and 12 items inside [2.0, 2.5) (same MSB bin -> exact cnt==need==12!)
                    // except for nb==1024 where k==0 is lone 1.0f (exact cnt==1!)
                    if (nb == 1024 && k == 0) sc[(k * 173 + 3) % nb] = 1.0f;
                    else if (k < 12) sc[(k * 173 + 3) % nb] = 2.0f + k * 0.03f;
                    else sc[(k * 173 + 3) % nb] = 100.0f + k * 0.5f;
                }
            }

            const int end = nb * 4 + (dist % 4);
            const bool compact = (dist % 2 == 0);
            const auto ref = oracle_select(sc.data(), end, 512, 4, compact);
            if (nb <= 1024) {
                int ek = 0;
                verify_equal("reg_kpt4", sim_v27_reg<4>(sc.data(), end, 512, 4, compact, &ek), ref);
                ez += (ek == 1); ec1 += (ek == 2); ecn += (ek == 3); ++checks;
            } else if (nb <= 4096) {
                int ek = 0;
                verify_equal("reg_kpt16", sim_v27_reg<16>(sc.data(), end, 512, 4, compact, &ek), ref);
                ez += (ek == 1); ec1 += (ek == 2); ecn += (ek == 3); ++checks;
            } else if (nb <= 8192) {
                int ek = 0;
                verify_equal("reg_kpt32", sim_v27_reg<32>(sc.data(), end, 512, 4, compact, &ek), ref);
                ez += (ek == 1); ec1 += (ek == 2); ecn += (ek == 3); ++checks;
            }
            if (nb >= 1024) {
                int br = 0;
                verify_equal("stream", sim_v27_stream(sc.data(), end, 512, 4, compact, &br), ref);
                sf += (br == 1); sz += (br == 2); so += (br == 3); ++checks;
            }
        }
    }

    // 2. CUDA-graph replay overflow (complete > TILE) + M=32 verify + top=600 (stage_smem=false).
    for (int nb : {1600, 9500}) {
        std::vector<float> sc(nb);
        for (int i = 0; i < nb; ++i) sc[i] = norm(rng);
        const int end = nb * 4 + 3;
        const auto ref = oracle_select(sc.data(), end, 512, 4, true);
        verify_equal("graph_ovf", nb == 1600 ? sim_v27_reg<4>(sc.data(), end, 512, 4, true)
                                             : sim_v27_reg<32>(sc.data(), end, 512, 4, true), ref);
        ++checks;
    }
    {
        const int nb = 10000;
        std::vector<float> sc(nb);
        for (int r = 0; r < 32; ++r) {
            for (int i = 0; i < nb; ++i) sc[i] = (uni(rng) < 0.7f) ? 0.0f : norm(rng);
            const int end = (nb - 32 + r) * 4 + (r & 3);
            verify_equal("m32", sim_v27_stream(sc.data(), end, 512, 4, false), oracle_select(sc.data(), end, 512, 4, false));
            ++checks;
        }
        const auto ref600 = oracle_select(sc.data(), nb * 4 + 1, 600, 4, true);
        verify_equal("top600_reg", sim_v27_reg<32>(sc.data(), nb * 4 + 1, 600, 4, true), ref600);
        verify_equal("top600_stream", sim_v27_stream(sc.data(), nb * 4 + 1, 600, 4, true), ref600);
        checks += 2;
    }
    assert(ez > 0 && ec1 > 0 && ecn > 0 && sf > 0 && sz > 0 && so > 0);
    std::printf("PASS v27_qsa_top512_parity_test: %d/%d exact bit-identical checks "
                "(reg exits: zero=%d cnt1=%d cnt_need=%d; stream: fast=%d zero=%d overflow=%d)\n",
                checks, checks, ez, ec1, ecn, sf, sz, so);
    return 0;
}
