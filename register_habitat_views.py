import habitat_sim
import cv2
import numpy as np
import quaternion
from habitat_pipeline import extract_3d_lines, run_registration, find_matches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()

    # Path to Replica dataset
    sim_cfg.scene_id = "/home/rueyday/habitat-data/replica_cad/stages/Stage_v3_sc0_staging.glb"
    sim_cfg.enable_physics = False
    # sim_cfg.gpu_device_id = -1  # Use CPU rendering
    
    # Define RGB Sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = np.array([0.0, 1.5, -0.7])
    rgb_spec.orientation = np.array([0.0, 0.0, 0.0])
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    
    # Define Depth Sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.position = np.array([0.0, 1.5, -0.7])
    depth_spec.orientation = np.array([0.0, 0.0, 0.0])
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
    
    # Define available actions
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
    }
    
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

def quaternion_to_rotation_matrix(q):
    """Convert quaternion to 3x3 rotation matrix"""
    return quaternion.as_rotation_matrix(q)

def get_agent_pose(sim):
    """Get current agent position and rotation"""
    agent_state = sim.get_agent(0).get_state()
    position = agent_state.position
    rotation = agent_state.rotation
    return position, rotation

# Storage for Reference Frame
ref_obs = None
ref_lines = []
ref_position = None
ref_rotation = None
current_pitch = -90.0  # Track pitch
running = True  # Control flag for main loop

try:
    print("Loading simulator")
    sim = habitat_sim.Simulator(make_cfg())
    agent_state = sim.get_agent(0).get_state()
    q = quaternion.from_rotation_vector(np.array([-np.pi/2, 0.0, 0.0]))
    agent_state.rotation = q
    sim.get_agent(0).set_state(agent_state)
    
    # Get sensor spec after simulator is initialized
    spec = sim.get_agent(0).agent_config.sensor_specifications[0]
    
    print("Simulator loaded successfully!")
except Exception as e:
    print(f"Error loading scene: {e}")
    import traceback
    traceback.print_exc()
    exit()

print("="*50)
print("CONTROLS:")
print("W: Move forward")
print("A/D: Turn left/right (Yaw)")
print("R/F: Look up/down (Pitch)")
print("SPACE: Set Reference Frame")
print("ENTER: Register Current View to Reference")
print("V: Visualize Last Registration")
print("ESC: Exit")
print("="*50 + "\n")

# Store registration results
registration_results = []

try:
    while running:
        obs = sim.get_sensor_observations()
        
        # Extract Live Lines
        live_lines = extract_3d_lines(obs, spec)
        
        # Process RGB
        rgb = obs["color_sensor"][:, :, :3]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # Draw Live Lines
        for l in live_lines:
            x1, y1, x2, y2 = l["2d"]
            cv2.line(rgb_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Process Depth
        depth = obs["depth_sensor"]
        depth_norm = np.clip(depth / 5.0, 0, 1) * 255
        depth_viz = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_JET)
        
        # If we have a reference, show matching
        if ref_obs is not None:
            ref_rgb = cv2.cvtColor(ref_obs["color_sensor"][:, :, :3], cv2.COLOR_RGB2BGR)
            
            # Draw reference lines
            for l in ref_lines:
                x1, y1, x2, y2 = l["2d"]
                cv2.line(ref_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Find matches for visualization
            m_ref, m_src = find_matches(ref_lines, live_lines)
            
            # Handle different return types from find_matches
            if isinstance(m_ref, list) and len(m_ref) > 0:
                num_matches = len(m_ref)
            else:
                num_matches = 0
            
            cv2.putText(ref_rgb, f"REF - Matches: {num_matches}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(rgb_bgr, f"LIVE - Lines: {len(live_lines)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            display = np.hstack((ref_rgb, rgb_bgr))
        else:
            cv2.putText(rgb_bgr, f"Lines: {len(live_lines)} | Press SPACE for reference", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            display = rgb_bgr
        
        cv2.imshow("Grassmann Registration Test", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Navigation controls
        if key == ord('w'): 
            sim.step("move_forward")
        elif key == ord('a'): 
            sim.step("turn_left")
        elif key == ord('d'): 
            sim.step("turn_right")
        elif key == ord('r'):
            # Pitch up
            current_pitch += 10.0
            current_pitch = min(current_pitch, 90.0)
            agent_state = sim.get_agent(0).get_state()
            pitch_quat = quaternion.from_rotation_vector(np.array([np.radians(current_pitch), 0.0, 0.0]))
            agent_state.rotation = pitch_quat
            sim.get_agent(0).set_state(agent_state)
            print(f"Look up (Pitch): {current_pitch:.0f}°")
        elif key == ord('f'):
            # Pitch down
            current_pitch -= 10.0
            current_pitch = max(current_pitch, -90.0)
            agent_state = sim.get_agent(0).get_state()
            pitch_quat = quaternion.from_rotation_vector(np.array([np.radians(current_pitch), 0.0, 0.0]))
            agent_state.rotation = pitch_quat
            sim.get_agent(0).set_state(agent_state)
            print(f"Look down (Pitch): {current_pitch:.0f}°")
        
        # Registration controls
        elif key == ord(' '):  # SPACE: Capture Reference
            ref_obs = obs
            ref_lines = live_lines.copy()
            ref_position, ref_rotation = get_agent_pose(sim)
            print(f"✓ Reference Frame Captured ({len(ref_lines)} lines)")
            print(f"  Position: {ref_position}")
        
        elif key == 13:  # ENTER: Run Registration
            if ref_obs is not None:
                print("\n" + "="*50)
                print("Running Registration...")
                print("="*50)
                
                # Get current ground truth pose
                curr_position, curr_rotation = get_agent_pose(sim)
                
                # Compute ground truth transformation
                # Transform from reference to current
                ref_rot_mat = quaternion_to_rotation_matrix(ref_rotation)
                curr_rot_mat = quaternion_to_rotation_matrix(curr_rotation)
                
                # Relative rotation: R_curr * R_ref^T
                true_rot = curr_rot_mat @ ref_rot_mat.T
                # Relative translation: t_curr - R_rel * t_ref
                true_t = curr_position - true_rot @ ref_position
                
                print(f"\nGROUND TRUTH:")
                print(f"  Reference Position: {ref_position}")
                print(f"  Current Position:   {curr_position}")
                print(f"  True Translation:   {true_t}")
                
                # Get matches
                m_ref, m_src = find_matches(ref_lines, live_lines)
                print(f"Matched {len(m_ref)} line pairs.")
                
                # Run registration
                R_est, t_est = run_registration(ref_lines, live_lines)
                
                if R_est is not None and t_est is not None:
                    print(f"\nESTIMATED:")
                    print(f"  Est. Translation:   {t_est}")
                    
                    # Compute errors
                    t_err_dist = np.linalg.norm(true_t - t_est)
                    
                    # Rotation error (angle in degrees)
                    relative_rot = R_est.T @ true_rot
                    cos_theta = (np.trace(relative_rot) - 1) / 2
                    cos_theta = np.clip(cos_theta, -1.0, 1.0)
                    r_err_deg = np.degrees(np.arccos(cos_theta))
                    
                    print(f"\nERRORS:")
                    print(f"  Translation Error:  {t_err_dist:.6f} units")
                    print(f"  Rotation Error:     {r_err_deg:.6f} degrees")
                    print("="*50)
                    
                    # Store results for later visualization
                    registration_results.append({
                        'ref_lines': [line.copy() for line in ref_lines],
                        'curr_lines': [line.copy() for line in live_lines],
                        'matches': (m_ref, m_src),
                        'true_rot': true_rot,
                        'true_t': true_t,
                        'est_rot': R_est,
                        'est_t': t_est,
                        't_error': t_err_dist,
                        'r_error': r_err_deg
                    })
                    print("Press 'V' to visualize this registration")
                else:
                    print("Registration failed - not enough matches")
            else:
                print("No reference frame set! Press SPACE first.")
        
        elif key == ord('v'):  # V: Visualize
            if registration_results:
                print("\nGenerating 3D visualization...")
                
                result = registration_results[-1]
                ref_lines = result['ref_lines']
                curr_lines = result['curr_lines']
                est_rot = result['est_rot']
                est_t = result['est_t']
                
                # Create visualization
                fig = plt.figure(figsize=(14, 10))
                ax = fig.add_subplot(111, projection='3d')
                
                # Plot ALL reference lines in BLUE
                for i, line in enumerate(ref_lines):
                    d_ref = np.array(line['dir'])
                    p_ref = np.array(line['pos'])
                    pts_ref = np.array([p_ref - d_ref*2, p_ref + d_ref*2])
                    ax.plot(pts_ref[:,0], pts_ref[:,1], pts_ref[:,2], 'b-', 
                           alpha=0.6, linewidth=2,
                           label='Reference Frame Lines' if i==0 else "")
                
                # Plot ALL current lines AFTER registration in RED
                for i, line in enumerate(curr_lines):
                    d_curr = np.array(line['dir'])
                    p_curr = np.array(line['pos'])
                    
                    # Apply estimated transformation (register current lines to reference frame)
                    p_reg = est_rot @ p_curr + est_t
                    d_reg = est_rot @ d_curr
                    
                    pts_reg = np.array([p_reg - d_reg*2, p_reg + d_reg*2])
                    ax.plot(pts_reg[:,0], pts_reg[:,1], pts_reg[:,2], 'r-', 
                           alpha=0.6, linewidth=2,
                           label='Current Frame Lines (Registered)' if i==0 else "")
                
                # Set labels and title
                ax.set_xlabel('X', fontsize=12)
                ax.set_ylabel('Y', fontsize=12)
                ax.set_zlabel('Z', fontsize=12)
                ax.set_title(f"Registration Result: Current Lines Transformed to Reference Frame\n"
                            f"Blue = Reference | Red = Current (after registration) | "
                            f"Trans Error: {result['t_error']:.4f} | Rot Error: {result['r_error']:.2f}°",
                            fontsize=13, fontweight='bold')
                ax.legend(fontsize=11, loc='upper right')
                
                # Set equal aspect ratio
                max_range = 3.0
                ax.set_xlim([-max_range, max_range])
                ax.set_ylim([-max_range, max_range])
                ax.set_zlim([-max_range, max_range])
                
                # Improve viewing angle
                ax.view_init(elev=20, azim=45)
                
                plt.tight_layout()
                plt.show(block=True)
                plt.pause(0.1)  # Allow the plot to render
                
                print("Visualization displayed!")
                print("Blue lines = Reference frame")
                print("Red lines = Current frame lines transformed to reference frame")
                print("If registration is perfect, red and blue lines should overlap")
            else:
                print("No registration results to visualize. Press ENTER first.")
        
        elif key == 27:  # ESC: Exit
            running = False
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")
except Exception as e:
    print(f"\nError during rendering: {e}")
    import traceback
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    plt.close('all')
    sim.close()
    print("Simulator closed")

# Post-processing: Show summary
if registration_results:
    print("\n" + "="*60)
    print("REGISTRATION SUMMARY")
    print("="*60)
    print(f"Total registrations performed: {len(registration_results)}")
    
    avg_t_error = np.mean([r['t_error'] for r in registration_results])
    avg_r_error = np.mean([r['r_error'] for r in registration_results])
    
    print(f"Average Translation Error: {avg_t_error:.6f} units")
    print(f"Average Rotation Error:    {avg_r_error:.6f} degrees")
    print("="*60)
else:
    print("\nNo registrations were performed.")