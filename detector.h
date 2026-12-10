//
// Created by Okomb on 10/12/2026.
//

#ifndef POC_IMMERSAXR_PROJECT_DETECTOR_H
#define POC_IMMERSAXR_PROJECT_DETECTOR_H

#endif //POC_IMMERSAXR_PROJECT_DETECTOR_H

#include <fstream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

// load labels from labels txt files
std::vector<std::string> load_class_list(std::string filename){

    std::vector<std::string> class_list = {};
    std::ifstream ifs(filename);
    std::string line;

    while (getline(ifs, line)){
        class_list.push_back(line);
    }
    return class_list;

}

void load_network(cv::dnn::Net &net, std::string filename){
    auto result = cv::dnn::readNet(filename);

    std::cout << "Running on CPU\n";
    result.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    result.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    net = result;
}

const std::vector<cv::Scalar> colors = {
        cv::Scalar(255, 255, 0),
        cv::Scalar(0, 255, 0),
        cv::Scalar(0, 255, 255),
        cv::Scalar(255, 0, 0)
};

const float INPUT_WIDTH = 640.0;
const float INPUT_HEIGHT = 640.0;
const float SCORE_THRESHOLD = 0.5;
const float NMS_THRESHOLD = 0.5;
const float CONFIDENCE_THRESHOLD = 0.5;

struct Detection
{
    int class_id;
    float confidence;
    cv::Rect box;
};

// letter boxing
cv::Mat letter_boxing_before_yolo(const cv::Mat &source) {
    int col = source.cols;
    int row = source.rows;
    int _max = MAX(col, row);

    cv::Mat result = cv::Mat::zeros(_max, _max, CV_8UC3);
    source.copyTo(result(cv::Rect(0, 0, col, row)));
    return result;

}

// Detection
void detect(cv::Mat &image, cv::dnn::Net &net, std::vector<Detection> &output, const std::vector<std::string> &className) {
    cv::Mat blob;


    auto input_img = letter_boxing_before_yolo(image);

    cv::dnn::blobFromImage(
            input_img,
            blob,
            1./255.,
            cv::Size(INPUT_WIDTH, INPUT_HEIGHT),
            cv::Scalar(),
            true,
            false
            );

    net.setInput(blob);
    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    // Map bounding boxes to original image size
    float x_factor = input_img.cols / INPUT_WIDTH;
    float y_factor = input_img.rows/INPUT_HEIGHT;


    float *data = (float *)outputs[0].data;
    const int dimensions = 85;
    const int rows = 25200;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    for (int i=0; i<rows; i++){

        // Confidence of current detection
        float confidence = data[4];

        if (confidence >= CONFIDENCE_THRESHOLD){
            float * class_scores = data + 5;
            cv::Mat scores(1, className.size(), CV_32FC1, class_scores);
            cv::Point  class_id;
            double max_class_score;

            minMaxLoc(scores, 0, &max_class_score, 0, &class_id);

            // If the class score is above the threshold, store the detection
            if (max_class_score > SCORE_THRESHOLD) {

                confidences.push_back(confidence);
                class_ids.push_back(class_id.x);

                // Calculate the bounding box coordinates
                float x = data[0];
                float y = data[1];
                float w = data[2];
                float h = data[3];
                int left = int((x - 0.5 * w) * x_factor);
                int top = int((y - 0.5 * h) * y_factor);
                int width = int(w * x_factor);
                int height = int(h * y_factor);
                boxes.push_back(cv::Rect(left, top, width, height));
            }


        }
        data += 85;

    }

    std::vector<int> nms_result;

    // Delete boxes
    cv::dnn::NMSBoxes(
            boxes,
            confidences,
            SCORE_THRESHOLD,
            NMS_THRESHOLD,
            nms_result
            );

    for (int i = 0; i < nms_result.size(); i++){
        int idx = nms_result[i];

        Detection result;
        result.class_id = class_ids[idx];
        result.confidence = confidences[idx];
        result.box = boxes[idx];

        output.push_back(result);

        // draw the final NMS bounding box and label
        cv::rectangle(image, boxes[idx], cv::Scalar(0, 255, 0), 3);
        std::string label = className[class_ids[idx]];
        cv::putText(
                image,
                label,
                cv::Point(boxes[idx].x,boxes[idx].y - 5),
                cv::FONT_HERSHEY_SIMPLEX,
                2,
                cv::Scalar(255, 255, 255),
                2);

    }

}


