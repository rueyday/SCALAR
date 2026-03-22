/*
 * Create synthetic stereo right images from RGB only (no depth).
 *
 * Method: apply a fixed horizontal pixel shift to the left image.
 * This is equivalent to assuming the entire scene is a flat plane at
 * constant depth:  depth = fx * baseline / disparity
 * Scale is completely arbitrary — no metric meaning whatsoever.
 * This intentionally preserves/exposes the monocular scale ambiguity.
 *
 * Usage:
 *   ./create_stereo_from_rgb <image_l_dir> <image_r_dir> [disparity_pixels=20]
 *
 * Input:  image_l_dir/000000.png, 000001.png, ...
 * Output: image_r_dir/000000.png, ... (left-shifted by disparity pixels)
 *
 * The virtual baseline can be back-calculated as:
 *   baseline = disparity * depth_assumed / fx
 * but depth_assumed is unknown, so baseline is meaningless.
 *
 * IMPORTANT: set dataset_params.yaml cam_bl to match the equivalent baseline:
 *   cam_bl = disparity / fx   (normalized, depth=1 assumption)
 * e.g. disparity=20px, fx=525 → cam_bl = 20/525 ≈ 0.0381m  (arbitrary units)
 */

#include <opencv2/opencv.hpp>
#include <boost/filesystem.hpp>
#include <boost/range/iterator_range.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <image_l_dir> <image_r_dir> [disparity_pixels=20]" << std::endl;
        return -1;
    }

    std::string input_dir  = argv[1];
    std::string output_dir = argv[2];
    int disparity = (argc > 3) ? std::stoi(argv[3]) : 20;

    boost::filesystem::create_directories(output_dir);

    // Collect all png files
    std::vector<boost::filesystem::path> files;
    for (auto& entry : boost::make_iterator_range(
             boost::filesystem::directory_iterator(input_dir), {})) {
        if (entry.path().extension() == ".png")
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    std::cout << "Found " << files.size() << " images. Disparity = "
              << disparity << " px." << std::endl;

    for (const auto& fpath : files) {
        std::string out_path = output_dir + "/" + fpath.filename().string();
        if (boost::filesystem::exists(out_path)) continue;

        cv::Mat img = cv::imread(fpath.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "Failed to read: " << fpath << std::endl;
            continue;
        }

        // Shift image left by `disparity` pixels (right camera sees things
        // shifted to the left vs. left camera for a positive baseline).
        cv::Mat right = cv::Mat::zeros(img.size(), img.type());
        // right[x] = left[x + disparity]
        if (disparity < img.cols) {
            img(cv::Rect(disparity, 0, img.cols - disparity, img.rows))
                .copyTo(right(cv::Rect(0, 0, img.cols - disparity, img.rows)));
        }

        cv::imwrite(out_path, right);
    }

    std::cout << "Done. Output in: " << output_dir << std::endl;
    std::cout << std::endl;
    std::cout << "For dataset_params.yaml, set:" << std::endl;
    std::cout << "  cam_bl: " << std::fixed << std::setprecision(6)
              << (double)disparity / 525.0
              << "  # = disparity(" << disparity << ") / fx(525) -- arbitrary units" << std::endl;

    return 0;
}
