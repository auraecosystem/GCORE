add_executable(gcore_runtime_tests runtime/runtime_tests.cpp)
target_link_libraries(gcore_runtime_tests PRIVATE GCORE::core)
target_compile_features(gcore_runtime_tests PRIVATE cxx_std_17)
add_test(NAME gcore_runtime_tests COMMAND gcore_runtime_tests)

add_executable(gcore_ir_tests ir/graph_tests.cpp)
target_link_libraries(gcore_ir_tests PRIVATE GCORE::core)
target_compile_features(gcore_ir_tests PRIVATE cxx_std_17)
add_test(NAME gcore_ir_tests COMMAND gcore_ir_tests)

add_executable(gcore_linear_tests linear/linear_tests.cpp)
target_link_libraries(gcore_linear_tests PRIVATE GCORE::core)
target_compile_features(gcore_linear_tests PRIVATE cxx_std_17)
add_test(NAME gcore_linear_tests COMMAND gcore_linear_tests)
