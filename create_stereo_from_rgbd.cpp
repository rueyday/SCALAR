/*
 * Create synthetic stereo right images from RGB-D data for pl-slam
 * Usage: ./create_stereo_from_rgbd <input_dir> <output_dir> [baseline_m] [fx]
 *
 * Input: frame-XXXXXX.color.png, frame-XXXXXX.depth.png
 * Output: image_r/XXXXXX.png (synthetic right view)
 *         image_l/XXXXXX.png (copy of color, already done with symlinks)
 *
 * The 7-scenes depth images are in millimeters (uint16)
 * Microsoft Kinect v1 intrinsics: fx=fy=525, cx=319.5, cy=239.5
 */

#include <opencv2/opencv.hpp>
#include <boost/filesystem.hpp>
#include <boost/range/iterator_range.hpp>
#include <boost/regex.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_dir> <output_right_dir> [baseline_m=0.1] [fx=525.0]" << std::endl;
        return -1;
    }

    std::string input_dir = argv[1];
    std::string output_dir = argv[2];
    double baseline = (argc > 3) ? std::stod(argv[3]) : 0.1;  // 10cm baseline
    double fx = (argc > 4) ? std::stod(argv[4]) : 525.0;

    boost::filesystem::create_directories(output_dir);

    // Find all depth images
    std::vector<std::string> depth_files;
    boost::regex expr("^frame-([0-9]+)\\.depth\\.png$");
    for (auto& entry : boost::make_iterator_range(boost::filesystem::directory_iterator(input_dir), {})) {
        std::string fname = entry.path().filename().string();
        boost::cmatch what;
        if (boost::regex_match(fname.c_str(), what, expr)) {
            depth_files.push_back(fname);
        }
    }
    std::sort(depth_files.begin(), depth_files.end());

    std::cout << "Found " << depth_files.size() << " depth images." << std::endl;

    int processed = 0;
    for (const auto& fname : depth_files) {
        // Extract frame number
        boost::cmatch what;
        boost::regex expr2("^frame-([0-9]+)\\.depth\\.png$");
        boost::regex_match(fname.c_str(), what, expr2);
        std::string num = what[1];

        std::string color_path = input_dir + "/" + "frame-" + num + ".color.png";
        std::string depth_path = input_dir + "/" + fname;
        std::string out_path   = output_dir + "/" + num + ".png";

        // Skip if output already exists
        if (boost::filesystem::exists(out_path)) {
            processed++;
            continue;
        }

        cv::Mat color = cv::imread(color_path, cv::IMREAD_COLOR);
        cv::Mat depth = cv::imread(depth_path, cv::IMREAD_UNCHANGED);

        if (color.empty() || depth.empty()) {
            std::cerr << "Failed to read: " << color_path << " or " << depth_path << std::endl;
            continue;
        }

        int rows = color.rows, cols = color.cols;
        cv::Mat right_img = cv::Mat::zeros(rows, cols, CV_8UC3);

        // For each pixel in left image, compute where it would appear in right image
        // Right camera is shifted by 'baseline' in x direction
        // disparity d = fx * baseline / depth_m
        // right_x = left_x - d
        for (int v = 0; v < rows; v++) {
            for (int u = 0; u < cols; u++) {
                uint16_t d_mm = depth.at<uint16_t>(v, u);
                if (d_mm == 0) continue;

                double depth_m = d_mm / 1000.0;
                double disp = fx * baseline / depth_m;
                int ur = (int)std::round(u - disp);

                if (ur >= 0 && ur < cols) {
                    right_img.at<cv::Vec3b>(v, ur) = color.at<cv::Vec3b>(v, u);
                }
            }
        }

        // Fill small holes using inpaint
        cv::Mat mask = cv::Mat::zeros(rows, cols, CV_8UC1);
        for (int v = 0; v < rows; v++)
            for (int u = 0; u < cols; u++)
                if (right_img.at<cv::Vec3b>(v,u) == cv::Vec3b(0,0,0))
                    mask.at<uint8_t>(v,u) = 255;

        cv::Mat right_inpainted;
        cv::inpaint(right_img, mask, right_inpainted, 3, cv::INPAINT_TELEA);

        cv::imwrite(out_path, right_inpainted);
        processed++;

        if (processed % 100 == 0)
            std::cout << "Processed " << processed << "/" << depth_files.size() << std::endl;
    }

    std::cout << "Done. Created " << processed << " right images." << std::endl;
    return 0;
}
