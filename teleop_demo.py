import habitat_sim
import cv2
import numpy as np
import os

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "/home/rueyday/habitat-data/replica_cad/stages/Stage_v3_sc0_staging.glb"
    sim_cfg.enable_physics = False
    sim_cfg.gpu_device_id = -1  # Use CPU rendering
    
    # Define RGB Sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = np.array([0.0, 1.5, 0.0])
    rgb_spec.orientation = np.array([0.0, 0.0, 0.0])
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    
    # Define Depth Sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    depth_spec.position = np.array([0.0, 1.5, 0.0])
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
        "look_up": habitat_sim.agent.ActionSpec(
            "look_up", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
        "look_down": habitat_sim.agent.ActionSpec(
            "look_down", habitat_sim.agent.ActuationSpec(amount=10.0)
        ),
    }
    
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

# Initialize Simulator
try:
    print("Loading simulator (CPU mode)...")
    sim = habitat_sim.Simulator(make_cfg())
    print("✓ Simulator loaded successfully!")
except Exception as e:
    print(f"✗ Error loading scene: {e}")
    import traceback
    traceback.print_exc()
    exit()

print("\n" + "="*50)
print("TELEOP CONTROLS")
print("="*50)
print("W: Move forward")
print("A/D: Turn left/right (Yaw)")
print("Q/E: Roll left/right")
print("R/F: Look up/down (Pitch)")
print("X: Quit")
print("="*50 + "\n")

# Track current roll angle
current_roll = 0.0

try:
    frame_count = 0
    while True:
        obs = sim.get_sensor_observations()
        
        # Process RGB
        rgb = obs["color_sensor"][:, :, :3]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # Process Depth
        depth = obs["depth_sensor"]
        depth_norm = np.clip(depth / 5.0, 0, 1) * 255
        depth_viz = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_JET)

        # Apply roll rotation to images
        if current_roll != 0:
            h, w = rgb_bgr.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, current_roll, 1.0)
            rgb_bgr = cv2.warpAffine(rgb_bgr, rotation_matrix, (w, h))
            depth_viz = cv2.warpAffine(depth_viz, rotation_matrix, (w, h))

        # Stack horizontally
        display = np.hstack((rgb_bgr, depth_viz))
        cv2.putText(display, f"Replica CAD - Roll: {current_roll:.0f}deg", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Habitat-Sim Teleop", display)
        
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('w'): 
            sim.step("move_forward")
        elif key == ord('a'): 
            sim.step("turn_left")
            print("Turn left (Yaw)")
        elif key == ord('d'): 
            sim.step("turn_right")
            print("Turn right (Yaw)")
        elif key == ord('r'):
            sim.step("look_up")
            print("Look up (Pitch)")
        elif key == ord('f'):
            sim.step("look_down")
            print("Look down (Pitch)")
        elif key == ord('q'):
            current_roll += 10.0
            print(f"Roll left: {current_roll:.0f}°")
        elif key == ord('e'):
            current_roll -= 10.0
            print(f"Roll right: {current_roll:.0f}°")
        elif key == ord('x'): 
            print("\nQuitting...")
            break

except KeyboardInterrupt:
    print("\n✓ Interrupted by user")
except Exception as e:
    print(f"\n✗ Error during rendering: {e}")
    import traceback
    traceback.print_exc()
finally:
    cv2.destroyAllWindows()
    sim.close()
    print("✓ Simulator closed")
    print(f"Total frames rendered: {frame_count}")
