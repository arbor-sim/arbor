add_executable(lfp EXCLUDE_FROM_ALL lfp.cpp)
add_dependencies(examples lfp)
target_link_libraries(lfp PRIVATE arbor arborio ext-tinyopt fmt::fmt-header-only)
configure_file(plot-lfp.py "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/plot-lfp.py" COPYONLY)
