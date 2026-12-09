#pragma once

#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

#include <arbor/export.hpp>
#include <arbor/morph/primitives.hpp>
#include <arbor/morph/morphology.hpp>

namespace arb {

struct mprovider;

class locset_tag {};

struct ARB_SYMBOL_VISIBLE locset {
    template <typename Impl,
              typename = std::enable_if_t<std::is_base_of<locset_tag, std::decay_t<Impl>>::value>>
    explicit locset(Impl&& impl):
        impl_(new wrap<Impl>(std::forward<Impl>(impl))) {}

    template <typename Impl,
              typename = std::enable_if_t<std::is_base_of<locset_tag, std::decay_t<Impl>>::value>>
    explicit locset(const Impl& impl):
        impl_(new wrap<Impl>(impl)) {}

    locset(locset&& other) = default;

    locset(const locset& other):
        impl_(other.impl_->clone()) {}

    locset& operator=(locset&& other) = default;

    locset& operator=(const locset& other) {
        impl_ = other.impl_->clone();
        return *this;
    }

    // The default constructor creates an empty "nil" set.
    locset();

    // Implicity convert mlocation and mlocation_lists to locsets.
    locset(mlocation other);
    locset(mlocation_list other);

    template <typename Impl,
              typename = std::enable_if_t<std::is_base_of<locset_tag, std::decay_t<Impl>>::value>>
    locset& operator=(Impl&& other) {
        impl_ = new wrap<Impl>(std::forward<Impl>(other));
        return *this;
    }

    friend mlocation_list thingify(const locset& p, const mprovider& m) { return p.impl_->thingify(m); }
    friend std::ostream& operator<<(std::ostream& o, const locset& p) { return p.impl_->print(o); }
    friend bool operator==(const locset& lhs, const locset& rhs) { return lhs.impl_->eq(*rhs.impl_.get()); }

    // The sum of two location sets.
    friend locset sum(locset, locset);

    template <typename ...Args>
    friend locset sum(locset l, locset r, Args... args) { return sum(sum(std::move(l), std::move(r)), std::move(args)...); }

    // The union of two location sets.
    friend locset join(locset, locset);

    template <typename ...Args>
    friend locset join(locset l, locset r, Args... args) { return join(join(std::move(l), std::move(r)), std::move(args)...); }

private:
    struct interface {
        virtual ~interface() {}
        virtual const void* type()                        const = 0;
        virtual std::unique_ptr<interface> clone()        const = 0;
        virtual std::ostream& print(std::ostream&)        const = 0;
        virtual mlocation_list thingify(const mprovider&) const = 0;
        virtual bool eq(const interface&)                 const = 0;
    };

    std::unique_ptr<interface> impl_;

    template <typename Impl>
    struct wrap: interface {
        explicit wrap(const Impl& impl): wrapped(impl) {}
        explicit wrap(Impl&& impl): wrapped(std::move(impl)) {}

        // we keep this instead of using RTTI
        static inline const int tag{};
        const void* type()                          const override final { return &tag; }
        std::unique_ptr<interface> clone()          const override final { return std::make_unique<wrap<Impl>>(wrapped); }
        mlocation_list thingify(const mprovider& m) const override final { return thingify_(wrapped, m); }
        std::ostream& print(std::ostream& o)        const override final { return o << wrapped; }
        bool eq(const interface& other)             const override final {
            if (other.type() == type()) {
                auto ptr = dynamic_cast<const wrap*>(&other);
                return wrapped == ptr->wrapped;
            }
            return false;
        }

        Impl wrapped;
    };
};

struct region;

namespace ls {

// Explicit location on morphology.
ARB_ARBOR_API locset location(msize_t branch, double pos);
inline
ARB_ARBOR_API locset location(mlocation loc) { return location(loc.branch, loc.pos); }

// Set of terminal nodes on a morphology.
ARB_ARBOR_API locset terminal();

// The root node of a morphology.
ARB_ARBOR_API locset root();

// Named locset.
ARB_ARBOR_API locset named(std::string);

// The null (empty) set.
ARB_ARBOR_API locset nil();

// Most distal points of a region.
ARB_ARBOR_API locset most_distal(region reg);

// Most proximal points of a region.
ARB_ARBOR_API locset most_proximal(region reg);

// Translate locations in locset distance μm in the distal direction
ARB_ARBOR_API locset distal_translate(locset ls, double distance);

// Translate locations in locset distance μm in the proximal direction
ARB_ARBOR_API locset proximal_translate(locset ls, double distance);

// Boundary points of a region.
ARB_ARBOR_API locset boundary(region reg);

// Completed boundary points of a region.
// (Boundary of completed components.)
ARB_ARBOR_API locset cboundary(region reg);

// Returns all locations in a locset that are also in the region.
ARB_ARBOR_API locset restrict_to(arb::locset ls, region reg);

// Returns locations that mark the segments.
ARB_ARBOR_API locset segment_boundaries();

// A range `left` to `right` of randomly selected locations with a
// uniform distribution from region `reg` generated using `seed`
ARB_ARBOR_API locset uniform(region reg, unsigned left, unsigned right, uint64_t seed);

// Proportional location on every branch.
ARB_ARBOR_API locset on_branches(double pos);

// Proportional locations on each component:
// For each component C of the region, find locations L
// s.t. dist(h, L) = r * max {dist(h, t) | t is a distal point in C}.
ARB_ARBOR_API locset on_components(double relpos, region reg);

// Set of locations in the locset with duplicates removed, i.e. the support of the input multiset
ARB_ARBOR_API locset support(locset);

// Set of locations removing duplicates and coincident points.
ARB_ARBOR_API locset unique(locset);

} // namespace ls

// Union of two locsets.
ARB_ARBOR_API locset intersect(locset, locset);

// Union of two locsets.
ARB_ARBOR_API locset join(locset, locset);

// Multiset sum of two locsets.
ARB_ARBOR_API locset sum(locset, locset);

} // namespace arb
