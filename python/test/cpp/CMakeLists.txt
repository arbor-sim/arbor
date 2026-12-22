# The unit-python test driver needs the googletest targets and the 'tests'
# target, which are only defined when the top-level BUILD_TESTING option is on.
if(NOT BUILD_TESTING)
    return()
endif()

set(unit_python_sources
    # Currently empty: the s expression tests were moved, however keep this
    # open for the inevitable tests that will be written in the future.

    # unit test driver
    test.cpp
)

add_executable(unit-python EXCLUDE_FROM_ALL ${unit_python_sources})
add_dependencies(tests unit-python)

add_library(unit-python-lib STATIC $<TARGET_OBJECTS:pyarb_obj>)
target_link_libraries(unit-python-lib PRIVATE arbor arborenv arborio pybind11::module)

target_compile_options(unit-python PRIVATE ${ARB_CXX_FLAGS_TARGET_FULL})
target_include_directories(
    unit-python PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${PROJECT_SOURCE_DIR}/python"
)

target_link_libraries(
    unit-python PRIVATE
    ext-gtest
    arbor
    unit-python-lib
    pybind11::module
)
