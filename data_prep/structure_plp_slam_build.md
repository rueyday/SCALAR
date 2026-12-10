# Structure-PLP-SLAM: build recipe and the five bugs that had to be fixed

Structure-PLP-SLAM is the mono front-end we use for ScanNet++ and NCLT
(KITTI already used it via `mono_best.db`). Its *native* line map is what makes
it usable — measured 2026-09-09 on the same scene, same reference and same
matcher, **Structure-PLP-SLAM 60.5% P@200 vs PL-SLAM + triangulation-from-poses
0.0%**, the latter with 0–3 true correspondences where the former has hundreds.

Out of the box, 8 of 30 ScanNet++ scenes crashed. All five causes below are
real bugs, four of them in the SLAM itself.

## Build (`build2/`, the one to use)

The original `build/` is unusable for two reasons: it was configured at a path
that no longer exists (`cmake` refuses to re-run in it), and it had
`BUILD_WITH_MARCH_NATIVE=ON`.

```bash
conda activate depth_anything            # supplies zmq, cppzmq and the MKL it links
export PKG_CONFIG_PATH=<dir with libzmq.pc>   # the env has libzmq.so but no .pc;
                                              # tools/ ships one under /tmp/splp_diag/pc
export LIBRARY_PATH=$CONDA_PREFIX/lib         # pkg-config yields a bare `-lzmq`
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MARCH_NATIVE=OFF \
  -DBUILD_EXAMPLES=ON -DBUILD_TESTS=OFF -DUSE_CCACHE=ON -DUSE_OPENMP=OFF \
  -DUSE_PANGOLIN_VIEWER=OFF -DINSTALL_PANGOLIN_VIEWER=OFF -DUSE_SOCKET_PUBLISHER=OFF \
  -DUSE_STACK_TRACE_LOGGER=ON -DUSE_ZMQ_LINE_PUBLISHER=ON \
  -DUSE_SSE_ORB=OFF -DUSE_SSE_FP_MATH=OFF -DUSE_GOOGLE_PERFTOOLS=OFF \
  -DCPPZMQ_INCLUDE_DIR=$CONDA_PREFIX/include \
  -DDBoW2_DIR=$HOME/.local/lib/cmake/DBoW2 -DDBoW2_INCLUDE_DIR=$HOME/.local/include \
  -DDBoW2_LIBRARY=$HOME/.local/lib/libdbow2.so \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -Dg2o_DIR=/usr/local/lib/cmake/g2o -Dspdlog_DIR=/usr/lib/x86_64-linux-gnu/cmake/spdlog \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
```

CONFIGURE TRAP: do **not** put base miniconda's `pkgconfig` on
`PKG_CONFIG_PATH`. It drags `-isystem $HOME/miniconda3/include` into every
translation unit, where a `fmt` v11 shadows the system fmt 9.1 that
`libspdlog-dev` was built against, and every file including `spdlog.h` fails
with `to_string_view redeclared as a different kind of entity`. The stale value
also survives in `CMakeCache.txt`, so fix it by deleting the build dir, not by
re-running cmake.

`USE_ZMQ_LINE_PUBLISHER=OFF` does not work: `feature/line_extractor.cc` includes
`<zmq.h>` unconditionally for its optional DeepLSD-server client, so the flag
only removes the include directory it needs. Leave it ON.

## The five bugs

1. **`BUILD_WITH_MARCH_NATIVE=ON` vs the external g2o.** `-march=native` enables
   AVX2, so Eigen wants 32-byte alignment, while the g2o at `/usr/local` was
   built with the default 16. SIGSEGV inside
   `global_bundle_adjuster::optimize()`. Fix: build with it OFF (the project's
   own default; the old cache had it ON).

2. **The ZMQ line publisher is a data race.** `line_zmq_publisher::run()` walks
   the live map from its own thread every 5 s with no lock on the mapping
   module. It read a half-written `cv::Mat` (`publish_once threw: (-215) 0 <=
   _dims && _dims <= CV_MAX_DIM`) and corrupted the heap — `corrupted
   double-linked list`, abort inside `assign_keypoints_to_grid`. It also bound
   `tcp://*:5557` by default, so back-to-back runs aborted on the held port.
   Fix (`example/run_tum_rgbd_slam_with_line.cc`): the publisher is now OPT-IN —
   an empty `--zmq-endpoint`, now the default, never starts the thread.

3. **Null landmark pointers reaching `will_be_erased()`.** SIGSEGV at `0x1e8`,
   the mutex offset inside a null `Line`. Fix: 38 `if (!x || x->…)` guards
   across `src/PLPSLAM/optimize/*.cc`. (Bug 5 was the underlying cause of most
   of these; the guards are cheap and stay.)

4. **`match_frame_and_landmarks_line` indexed the wrong vector.** `idx` is a
   KEYLINE index (it comes from `get_keylines_in_cell` and indexes `_lbd_descr`
   / `_landmarks_line`) but was used as `frm.undist_keypts_.at(idx).octave` —
   the ORB KEYPOINT vector. Any frame with more keylines than keypoints throws
   `vector::_M_range_check` and aborts. That is precisely the low-texture,
   line-rich frame this project targets, and it is *more* likely the smaller
   `Feature.max_num_keypoints` is. The sibling
   `match_current_and_last_frames_line` already does it correctly. Fix:
   `frm._keylsd.at(idx).octave`.
   NOTE this fix accepts more line matches, which made bug 5 fire more often —
   the two must be applied together.

5. **`map_database::clear()` never freed the line landmarks** — THE root cause.
   It deletes point landmarks, keyframes and planes, but leaves `_landmarks_line`
   untouched. So after every tracking reset the keyframes are gone while the
   previous map's `Line` objects survive, each still holding observations that
   point at freed keyframes. The next monocular initialization runs a global BA
   over `get_all_landmarks_line()` and dereferences one:
   SIGSEGV at `global_bundle_adjuster.cc:254`
   (`keyfrm->_inv_level_sigma_sq_lsd.size()` on a freed keyframe), or
   `std::out_of_range` with a garbage `size()` when the freed memory has been
   reused. This is why every remaining crash happened immediately after
   `tracking lost … resetting system`, and why scenes that never lost tracking
   were fine. Fix: delete and clear `_landmarks_line` / `_local_landmarks_line`
   in `clear()`, matching what is already done for points.

After 5, scenes with up to 9 tracking resets complete normally.

## Running

`data_prep/indoor/run_splp_maps.sh` (parallel, retries, per-run logs). Two further traps it
encodes: `run_tum_rgbd_slam` is POINT-ONLY — the line pipeline is
`run_tum_rgbd_slam_with_line`; and `tum_rgbd_sequence` requires `depth.txt` even
in monocular mode, though `mono_tracking` never reads it, so a copy of `rgb.txt`
is enough.

`data_prep/indoor/splp_sweep.sh` runs the whole thing under several feature/initializer
settings (`data_prep/common/make_splp_variants.py`), validates each with
`data_prep/indoor/validate_splp_maps.py`, and `data_prep/indoor/splp_pick_best.py` chooses one global
variant plus per-sequence fallbacks.
