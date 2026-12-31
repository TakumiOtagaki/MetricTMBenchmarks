// One row of an exact, exhaustive eight-residue screen. The caller provides
// floored millangstrom lengths and lower bounds on the two-residue shortfall.
#include <cstddef>
#include <cstdint>

extern "C" std::size_t gcaa_open_row(const std::uint32_t *features,
                                     const std::uint32_t *shortfalls,
                                     std::size_t query,
                                     std::uint32_t required,
                                     std::uint32_t *open_ids) {
    constexpr std::size_t matchings = 8;
    constexpr std::size_t edges = 4;
    constexpr std::size_t stride = matchings * edges;
    const auto *query_features = features + query * stride;
    std::size_t count = 0;
    for (std::size_t previous = 0; previous < query; ++previous) {
        const auto *prior_features = features + previous * stride;
        bool rejected = false;
        for (std::size_t m = 0; m < matchings && !rejected; ++m) {
            std::uint32_t total = 0;
            for (std::size_t j = m * edges; j < (m + 1) * edges; ++j) {
                const auto a = query_features[j];
                const auto b = prior_features[j];
                const auto gap = a > b ? a - b : b - a;
                total += shortfalls[gap > 0 ? gap - 1 : 0];
            }
            rejected = total > required;
        }
        if (!rejected) {
            open_ids[count++] = static_cast<std::uint32_t>(previous);
        }
    }
    return count;
}
