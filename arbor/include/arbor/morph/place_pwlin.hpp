#pragma once

// 'Place' morphology in 3-d by applying an isometry to
// sample points and interpolating linearly.
#include <utility>

#include <arbor/export.hpp>
#include <arbor/morph/morphology.hpp>
#include <arbor/morph/primitives.hpp>
#include <arbor/morph/isometry.hpp>


namespace arb {

struct place_pwlin_data;

struct ARB_ARBOR_API place_pwlin {
    // With with_index set, build a spatial index over the placed segments that
    // closest() uses to avoid scanning all of them. Results are unchanged; the
    // index costs about as much to build as a few dozen full-scan queries (the
    // ratio grows with the number of segments), so it pays for itself only
    // when a place_pwlin answers many queries.
    explicit place_pwlin(const morphology& m, const isometry& iso = isometry{}, bool with_index = false);

    // Any point corresponding to the location loc.
    mpoint at(mlocation loc) const;

    // All points corresponding to the location loc.
    std::vector<mpoint> all_at(mlocation loc) const;

    // A minimal set of segments or part segments whose union is coterminous with extent.
    std::vector<msegment> segments(const mextent& extent) const;

    // Maximal set of segments or part segments whose union is coterminous with extent.
    std::vector<msegment> all_segments(const mextent& extent) const;

    // The closest location to p. Returns the location and its distance from the input coordinates. Ties are broken in favour of the most proximal point
    std::pair<mlocation, double> closest(double x, double y, double z) const;

    // The closest location to p. Returns all possible locations and their shared distance from the input coordinates.
    std::pair<std::vector<mlocation>, double> all_closest(double x, double y, double z) const;

private:
    std::shared_ptr<place_pwlin_data> data_;
};

} // namespace arb


