# Work-around for the "clang from Homebrew, libc++ from where?" situation
# (call once, from the top-level CMakeLists.txt; the directory properties it
# sets are inherited by all subdirectories added afterwards).
#
# Homebrew deploys libc++ along with its llvm formula. A clang from that
# formula uses those headers, but unless it is told otherwise it links against
# the system libc++ from the macOS SDK, which is a different library. Point
# the build at the libc++ that belongs to the compiler we are using.
# See llvm/llvm-project#155531 and Homebrew/homebrew-core#235411.
#
# Nothing here assumes that Homebrew exists: if no libc++ is found next to the
# compiler, the work-around quietly does nothing. Use -DARB_HOMEBREW_LIBCXX=OFF
# to switch it off entirely, e.g. when a mixture of headers and libraries has
# to be pinned some other way.

option(ARB_HOMEBREW_LIBCXX
    "Use the libc++ that comes with the clang being used to build (macOS only)" ON)
mark_as_advanced(ARB_HOMEBREW_LIBCXX)

# Point the build at the libc++ of the LLVM installation in `prefix`.
function(arb_libcxx_from_prefix prefix)
    set(arb_libcxx_include "${prefix}/include/c++/v1" PARENT_SCOPE)
    set(arb_libcxx_library "${prefix}/lib/c++" PARENT_SCOPE)
endfunction()

function(apply_homebrew_libcxx_workaround)
    if(NOT ARB_HOMEBREW_LIBCXX)
        return()
    endif()

    # Only clang on macOS can hit this, and only a clang that ships its own
    # libc++ (Homebrew's llvm formula, a hand-built LLVM, ...). The Apple clang
    # of the command line tools uses the SDK's libc++ for headers and for
    # linking, which is consistent by construction -- pointing it at another
    # libc++ would *cause* the mismatch rather than fix it. GCC, and every
    # platform that is not macOS, has nothing to fix here.
    if(NOT APPLE)
        return()
    endif()
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        return()
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        return()
    endif()

    # Which libc++ belongs to this compiler? Ask the compiler where it lives
    # rather than asking Homebrew for a prefix: follow the compiler itself, so
    # that an absent, relocated or non-Homebrew LLVM all behave the same way.
    get_filename_component(arb_compiler "${CMAKE_CXX_COMPILER}" REALPATH)
    get_filename_component(arb_compiler_dir "${arb_compiler}" DIRECTORY)
    get_filename_component(arb_llvm_prefix "${arb_compiler_dir}" DIRECTORY)

    # A clang installation carries its libc++ next to itself.
    if(IS_DIRECTORY "${arb_llvm_prefix}/include/c++/v1")
        arb_libcxx_from_prefix("${arb_llvm_prefix}")
    else()
        # Not a self-contained LLVM layout (a stripped or symlinked install,
        # say): an LLVM that CMake can locate may still know where its libc++
        # is. Quietly, and without requiring it.
        set(arb_candidates "")
        find_package(llvm CONFIG QUIET)
        if(LLVM_INSTALL_PREFIX)
            list(APPEND arb_candidates "${LLVM_INSTALL_PREFIX}")
        endif()
        if(LLVM_LIBRARY_DIR)
            get_filename_component(arb_from_libdir "${LLVM_LIBRARY_DIR}/.." ABSOLUTE)
            list(APPEND arb_candidates "${arb_from_libdir}")
        endif()
        foreach(prefix IN LISTS arb_candidates)
            if(IS_DIRECTORY "${prefix}/include/c++/v1")
                arb_libcxx_from_prefix("${prefix}")
                break()
            endif()
        endforeach()
    endif()

    if(NOT arb_libcxx_include)
        message(STATUS
            "No libc++ found next to ${CMAKE_CXX_COMPILER}; using the default C++ standard library.")
        return()
    endif()

    message(STATUS "Using libc++ from ${arb_libcxx_include}")
    include_directories(SYSTEM ${arb_libcxx_include})
    if(IS_DIRECTORY "${arb_libcxx_library}")
        link_directories(${arb_libcxx_library})
    endif()
endfunction()
