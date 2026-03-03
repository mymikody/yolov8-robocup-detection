#include <iostream>
#include <vector>
#include <string>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

// Class names
const std::vector<std::string> class_names = {
    "Ball", "Goalpost", "Person", "Opponent", "LCross", "TCross", "XCross", "PenaltyPoint"
};

int main() {
    try {
        // ONNX Runtime Setup
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);

        Ort::Session session(env,
            L"C:/Users/laure/Documents/yolo_webcam_test/yolo_cpp_test/det.onnx",
            session_options);

        std::cout << "Model loaded successfully!" << std::endl;

        Ort::AllocatorWithDefaultOptions allocator;
        
        auto inputNamePtr = session.GetInputNameAllocated(0, allocator);
        auto outputNamePtr = session.GetOutputNameAllocated(0, allocator);
        const char* inputName = inputNamePtr.get();
        const char* outputName = outputNamePtr.get();

        //  OpenCV Webcam Setup
        cv::VideoCapture cap(0);
        if (!cap.isOpened()) {
            std::cerr << "ERROR: Could not open webcam!" << std::endl;
            return -1;
        }
        std::cout << "Webcam opened successfully!" << std::endl;

        cv::Mat frame;
        while (true) {
            cap >> frame;
            if (frame.empty()) break;

            // Preprocess Frame
            cv::Mat resized, rgb;
            cv::resize(frame, resized, cv::Size(640, 640));
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
            rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

            // Flatten HWC -> CHW
            std::vector<float> inputTensorValues(1 * 3 * 640 * 640);
            int index = 0;
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 640; y++)
                    for (int x = 0; x < 640; x++)
                        inputTensorValues[index++] = rgb.at<cv::Vec3f>(y, x)[c];

            std::array<int64_t, 4> inputShape{1, 3, 640, 640};
            Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo, inputTensorValues.data(), inputTensorValues.size(),
                inputShape.data(), inputShape.size()
            );

            // Run Inference
            auto outputTensors = session.Run(
                Ort::RunOptions{nullptr}, &inputName, &inputTensor, 1, &outputName, 1
            );

            float* outputData = outputTensors[0].GetTensorMutableData<float>();
            auto outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            int numChannels = outputShape[1]; 
            int numPredictions = outputShape[2];  

            // Decode Predictions
            for (int i = 0; i < numPredictions; i++) {

                float cx = outputData[0 * numPredictions + i];
                float cy = outputData[1 * numPredictions + i];
                float w  = outputData[2 * numPredictions + i];
                float h  = outputData[3 * numPredictions + i];

                // Find best class score
                float bestScore = 0.0f;
                int classId = -1;
                for (int c = 0; c < 8; c++) { // 8 classes
                    float score = outputData[(4 + c) * numPredictions + i];
                    if (score > bestScore) {
                        bestScore = score;
                        classId = c;
                    }
                }

                if (bestScore < 0.4f) continue; // confidence threshold

                // Convert cx,cy,w,h to pixel coordinates
                float x0 = (cx - w/2.f) * frame.cols / 640.f;
                float y0 = (cy - h/2.f) * frame.rows / 640.f;
                float x1 = (cx + w/2.f) * frame.cols / 640.f;
                float y1 = (cy + h/2.f) * frame.rows / 640.f;

                // Draw rectangle + class label
                cv::rectangle(frame, cv::Point(int(x0), int(y0)), cv::Point(int(x1), int(y1)),
                              cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, class_names[classId], cv::Point(int(x0), int(y0)-5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
            }

            // Show Frame
            cv::imshow("YOLOv8 Webcam", frame);
            if (cv::waitKey(1) == 27) break; // ESC to quit
        }

        cap.release();
        cv::destroyAllWindows();
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime exception: " << e.what() << std::endl;
    }

    return 0;
}