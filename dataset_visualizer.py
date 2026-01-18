import habitat_sim
import cv2
import numpy as np

def make_cfg():
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = "path/to/replica/room_0/mesh.ply" # Update this path!
    sim_cfg.enable_physics = False # Use kinematic navigation
    
    # Define RGB Sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "color_sensor"
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = [0, 1.5, 0] # Height of 1.5 meters
    
    # Define Depth Sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth_sensor"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [480, 640]
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
    
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

# Initialize Simulator
try:
    sim = habitat_sim.Simulator(make_cfg())
except Exception as e:
    print(f"Error loading scene: {e}. Check your file paths!")
    exit()

print("--- TELEOP ACTIVE ---")
print("W/S: Move, A/D: Turn, Q: Quit")

while True:
    # Get the RGB and Depth data
    obs = sim.get_sensor_observations()
    
    # Process RGB
    rgb = obs["color_sensor"][:, :, :3]
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    
    # Process Depth (Replica depth is in meters)
    depth = obs["depth_sensor"]
    # Colorize depth for the cool factor: 0m to 5m
    depth_norm = np.clip(depth / 5.0, 0, 1) * 255
    depth_viz = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_JET)

    # UI: Stack them horizontally
    display = np.hstack((rgb_bgr, depth_viz))
    cv2.putText(display, "Replica Sim: RGB | Depth", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    cv2.imshow("Mac Teleop", display)

    # Handle Keys
    key = cv2.waitKey(1) & 0xFF
    if key == ord('w'): sim.step("move_forward")
    elif key == ord('s'): sim.step("move_backward")
    elif key == ord('a'): sim.step("turn_left")
    elif key == ord('d'): sim.step("turn_right")
    elif key == ord('q'): break

cv2.destroyAllWindows()
sim.close()