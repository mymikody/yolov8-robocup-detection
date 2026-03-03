cmake_minimum_required(VERSION 3.10)
project(yolo_cpp_test)

set(CMAKE_CXX_STANDARD 17)

# ---- OpenCV ----
set(OpenCV_DIR "C:/Users/laure/Downloads/opencv/build")
find_package(OpenCV REQUIRED)

# ---- ONNX Runtime ----
set(ONNXRUNTIME_DIR "C:/Users/laure/Downloads/onnxruntime-win-x64-1.24.1/onnxruntime-win-x64-1.24.1")

include_directories(${ONNXRUNTIME_DIR}/include)
link_directories(${ONNXRUNTIME_DIR}/lib)

add_executable(yolo_test main.cpp)

target_link_libraries(yolo_test
    ${OpenCV_LIBS}
    onnxruntime
)
