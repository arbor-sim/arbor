.. _numerics:

Numerical methods
===================================

Here we document which numerical methods are applied to solve
the differential equations of the cable cells and mechanisms.

Passive cable
-------------

Integration of the cable equation: implicit Euler via
linearized set of equations and Thomas algorithm.

Mechanisms
----------

`cnexp`: for equations linear in the state, ``s' = a*s + b``, one step of
the (1,1) Pade approximant of the exponential Euler update,
``s <- (s*(2 + a*dt) + 2*b*dt)/(2 - a*dt)``. This is second order and
A-stable, but for ``a*dt < -2`` (a time constant below ``dt/2``) the step
factor is negative and the state alternates around its steady state.

Implicit Euler `sparse`.

Euler-Maruyama (explicit Euler) `stochastic`
