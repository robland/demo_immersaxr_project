#include <cstdio>
#include <opencv2/opencv.hpp>
#include "detector.h"


int main(int argc, char **argv)
{
    // Load class list
    std::vector<std::string> class_list = load_class_list(argv[0]);

    // Load input image
    std::string image_path = cv::samples::findFile(argv[1]);
    cv::Mat frame = cv::imread(image_path, cv::IMREAD_COLOR);

    // Load the  modeL
    cv::dnn::Net net;
    load_network(net, argv[2]);

    // Vector to store detection results
    std::vector<Detection> output;
    // Run detection on the input image
    detect(frame, net, output, class_list);

    // Save the result to a file
    cv::imwrite("test.png", frame);

    while (true)
    {
        // display image
        cv::imshow("image",frame);

        // Exit the loop if any key is pressed
        if (cv::waitKey(1) != -1)
        {
            std::cout << "finished by user\n";
            break;
        }
    }

    std::cout << "Processing complete. Image saved /n";
    return 0;
}