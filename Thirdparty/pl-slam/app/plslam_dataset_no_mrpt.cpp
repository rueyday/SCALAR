/*****************************************************************************
**  PL-SLAM dataset runner without MRPT visualization                      **
**  Saves trajectory to file for evaluation                                 **
*****************************************************************************/

#include <stereoFrame.h>
#include <stereoFrameHandler.h>
#include <boost/filesystem.hpp>

#include <mapFeatures.h>
#include <mapHandler.h>

#include <dataset.h>
#include <timer.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace StVO;
using namespace PLSLAM;
using namespace std;

void showHelp();
bool getInputArgs(int argc, char **argv, std::string &dataset_name, int &frame_offset, int &frame_number, int &frame_step, std::string &config_file, std::string &output_file);

int main(int argc, char **argv)
{
    // read inputs
    string dataset_name, config_file, output_file;
    int frame_offset = 0, frame_number = 0, frame_step = 1;
    if (!getInputArgs(argc, argv, dataset_name, frame_offset, frame_number, frame_step, config_file, output_file)) {
        showHelp();
        return -1;
    }

    if (!config_file.empty()) SlamConfig::loadFromFile(config_file);

    if (SlamConfig::hasPoints() && !SlamConfig::dbowVocP().empty() &&
            (!boost::filesystem::exists(SlamConfig::dbowVocP()) || !boost::filesystem::is_regular_file(SlamConfig::dbowVocP()))) {
        cout << "Invalid vocabulary for points: " << SlamConfig::dbowVocP() << endl;
        return -1;
    }

    if (SlamConfig::hasLines() && !SlamConfig::dbowVocL().empty() &&
            (!boost::filesystem::exists(SlamConfig::dbowVocL()) || !boost::filesystem::is_regular_file(SlamConfig::dbowVocL()))) {
        cout << "Invalid vocabulary for lines: " << SlamConfig::dbowVocL() << endl;
        return -1;
    }

    if (SlamConfig::dbowVocP().empty() && SlamConfig::dbowVocL().empty()) {
        cout << "Note: Vocabulary paths empty - loop closure disabled." << endl;
    }

    // dataset path is passed directly
    boost::filesystem::path dataset_path(dataset_name);
    if (!boost::filesystem::exists(dataset_path) || !boost::filesystem::is_directory(dataset_path)) {
        cout << "Invalid dataset path: " << dataset_name << endl;
        return -1;
    }

    cout << endl << "Initializing PL-SLAM...." << flush;

    string dataset_dir = dataset_path.string();
    PinholeStereoCamera*  cam_pin = new PinholeStereoCamera((dataset_path / "dataset_params.yaml").string());
    Dataset dataset(dataset_dir, *cam_pin, frame_offset, frame_number, frame_step);

    // create PLSLAM object
    PLSLAM::MapHandler* map = new PLSLAM::MapHandler(cam_pin);

    cout << " ... done. " << endl;

    // output trajectory file
    ofstream traj_file;
    if (!output_file.empty()) {
        traj_file.open(output_file);
        traj_file << "# frame tx ty tz qx qy qz qw" << endl;
        traj_file << fixed << setprecision(9);
    }

    Timer timer;

    // initialize and run PL-StVO
    int frame_counter = 0;
    StereoFrameHandler* StVO = new StereoFrameHandler(cam_pin);
    Mat img_l, img_r;

    // accumulated pose (world-to-camera)
    Matrix4d Twc = Matrix4d::Identity();

    while (dataset.nextFrame(img_l, img_r))
    {
        if( frame_counter == 0 ) // initialize
        {
            StVO->initialize(img_l, img_r, 0);
            PLSLAM::KeyFrame* kf = new PLSLAM::KeyFrame( StVO->prev_frame, 0 );
            map->initialize( kf );

            // save initial pose
            if (traj_file.is_open()) {
                traj_file << frame_counter << " 0 0 0 0 0 0 1" << endl;
            }
        }
        else // run
        {
            // PL-StVO
            timer.start();
            StVO->insertStereoPair( img_l, img_r, frame_counter );
            StVO->optimizePose();
            double t1 = timer.stop(); //ms
            cout << "------------------------------------------   Frame #" << frame_counter
                 << "   ----------------------------------------" << endl;
            cout << endl << "VO Runtime: " << t1 << " ms" << endl;

            // accumulate pose
            Twc = Twc * StVO->curr_frame->DT.inverse();

            // extract translation and rotation from Twc
            Matrix3d R = Twc.block<3,3>(0,0);
            Vector3d t = Twc.block<3,1>(0,3);

            // convert rotation matrix to quaternion
            Eigen::Quaterniond q(R);

            if (traj_file.is_open()) {
                traj_file << frame_counter << " "
                          << t(0) << " " << t(1) << " " << t(2) << " "
                          << q.x() << " " << q.y() << " " << q.z() << " " << q.w()
                          << endl;
            }

            cout << "Pose: t=[" << t.transpose() << "]" << endl;

            // check if a new keyframe is needed
            if( StVO->needNewKF() )
            {
                cout <<         "#KeyFrame:     " << map->max_kf_idx + 1;
                cout << endl << "#Points:       " << map->map_points.size();
                cout << endl << "#Segments:     " << map->map_lines.size();
                cout << endl << endl;

                // grab StF and update KF in StVO
                PLSLAM::KeyFrame* curr_kf = new PLSLAM::KeyFrame( StVO->curr_frame );
                StVO->currFrameIsKF();
                map->addKeyFrame( curr_kf );
            }

            // update StVO
            StVO->updateFrame();
        }

        frame_counter++;
    }

    // finish SLAM
    cout << endl << "Finishing SLAM..." << endl;
    map->finishSLAM();

    // perform GBA
    cout << endl << "Performing Global Bundle Adjustment..." ;
    map->globalBundleAdjustment();
    cout << " ... done." << endl;

    // Save optimized trajectory (from keyframes)
    if (traj_file.is_open()) {
        traj_file << "# Keyframe poses after GBA" << endl;
        for (PLSLAM::KeyFrame* kf : map->map_keyframes) {
            if (!kf) continue;
            Matrix4d Twc_kf = kf->T_kf_w.inverse();
            Matrix3d R_kf = Twc_kf.block<3,3>(0,0);
            Vector3d t_kf = Twc_kf.block<3,1>(0,3);
            Eigen::Quaterniond q_kf(R_kf);
            traj_file << "kf " << kf->kf_idx << " "
                      << t_kf(0) << " " << t_kf(1) << " " << t_kf(2) << " "
                      << q_kf.x() << " " << q_kf.y() << " " << q_kf.z() << " " << q_kf.w()
                      << endl;
        }
        traj_file.close();
        cout << "Trajectory saved to: " << output_file << endl;
    }

    // Save point cloud as PLY
    if (!output_file.empty()) {
        string points_ply = output_file.substr(0, output_file.rfind('.')) + "_points.ply";
        ofstream pts_out(points_ply);
        // count valid
        int npts = 0;
        for (PLSLAM::MapPoint* mp : map->map_points)
            if (mp && mp->inlier) npts++;
        pts_out << "ply\nformat ascii 1.0\nelement vertex " << npts << "\n"
                << "property float x\nproperty float y\nproperty float z\nend_header\n";
        pts_out << fixed << setprecision(6);
        for (PLSLAM::MapPoint* mp : map->map_points) {
            if (!mp || !mp->inlier) continue;
            pts_out << mp->point3D(0) << " " << mp->point3D(1) << " " << mp->point3D(2) << "\n";
        }
        pts_out.close();
        cout << "Point cloud saved to: " << points_ply << " (" << npts << " points)" << endl;

        // Save line cloud as PLY (each line = two vertices + one edge)
        string lines_ply = output_file.substr(0, output_file.rfind('.')) + "_lines.ply";
        ofstream lns_out(lines_ply);
        int nlns = 0;
        for (PLSLAM::MapLine* ml : map->map_lines)
            if (ml && ml->inlier) nlns++;
        lns_out << "ply\nformat ascii 1.0\nelement vertex " << nlns * 2 << "\n"
                << "property float x\nproperty float y\nproperty float z\n"
                << "element edge " << nlns << "\n"
                << "property int vertex1\nproperty int vertex2\nend_header\n";
        lns_out << fixed << setprecision(6);
        int vi = 0;
        for (PLSLAM::MapLine* ml : map->map_lines) {
            if (!ml || !ml->inlier) continue;
            lns_out << ml->line3D(0) << " " << ml->line3D(1) << " " << ml->line3D(2) << "\n";
            lns_out << ml->line3D(3) << " " << ml->line3D(4) << " " << ml->line3D(5) << "\n";
            vi += 2;
        }
        for (int i = 0; i < nlns; i++)
            lns_out << (i*2) << " " << (i*2+1) << "\n";
        lns_out.close();
        cout << "Line cloud saved to:  " << lines_ply << " (" << nlns << " lines)" << endl;
    }

    cout << endl << "Done. Processed " << frame_counter << " frames." << endl;

    return 0;
}

void showHelp() {
    cout << endl << "Usage: ./plslam_dataset_no_mrpt <dataset_path> [options]" << endl
         << "Options:" << endl
         << "\t-o Offset (number of frames to skip)" << endl
         << "\t-n Number of frames to process" << endl
         << "\t-s Parameter to skip s-1 frames (default 1)" << endl
         << "\t-c Config file" << endl
         << "\t-p Output trajectory file path" << endl
         << endl;
}

bool getInputArgs(int argc, char **argv, std::string &dataset_name, int &frame_offset, int &frame_number, int &frame_step, std::string &config_file, std::string &output_file) {

    if( argc < 2 || argc > 12 || (argc % 2) == 1 )
        return false;

    dataset_name = argv[1];
    int nargs = argc/2 - 1;
    for( int i = 0; i < nargs; i++ )
    {
        int j = 2*i + 2;
        if( string(argv[j]) == "-o" )
            frame_offset = stoi(argv[j+1]);
        else if( string(argv[j]) == "-n" )
            frame_number = stoi(argv[j+1]);
        else if( string(argv[j]) == "-s" )
            frame_step = stoi(argv[j+1]);
        else if (string(argv[j]) == "-c")
            config_file = string(argv[j+1]);
        else if (string(argv[j]) == "-p")
            output_file = string(argv[j+1]);
        else
            return false;
    }

    return true;
}
