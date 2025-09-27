import os
import cv2
import csv
import napari
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from scipy.signal import savgol_filter, find_peaks
from scipy.spatial.distance import cdist
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment


def find_th_value(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    signal = gray.ravel()
    signal = np.bincount(signal, minlength=256)[:90]
    savgol_signal = savgol_filter(signal, 21, 2) #window_length=61, polyorder=3
    plt.figure()
    plt.plot(np.arange(90) ,savgol_signal)
    plt.show()

    # Detect local maxima in the signal
    maxima_indices, _ = find_peaks(savgol_signal, distance=1, prominence=0.5)
    maxima = np.column_stack((maxima_indices, savgol_signal[maxima_indices]))

    # Detect local minima by inverting the signal
    minima_indices, _ = find_peaks(-savgol_signal, distance=1, prominence=0.5)
    minima = np.column_stack((minima_indices, savgol_signal[minima_indices]))

    print(np.array(minima)[:, 0])

    plt.figure()
    plt.plot(np.arange(256) ,savgol_signal)
    plt.plot(np.array(maxima)[:, 0], np.array(maxima)[:, 1], 'ro', label='max peaks')
    plt.plot(np.array(minima)[:, 0], np.array(minima)[:, 1], 'ko', label='min peaks')


    ret, mask = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    plt.figure()
    plt.imshow(gray)
    plt.imshow(mask, alpha=0.4)

    ret, mask = cv2.threshold(gray, int(np.array(minima)[:, 0][0]), 255, cv2.THRESH_BINARY_INV)
    plt.figure()
    plt.imshow(gray)
    plt.imshow(mask, alpha=0.4)

    plt.show()


def exclude_area(img):
    viewer = napari.Viewer()
    viewer.add_image(img, name='image')
    viewer.add_labels(img, name='mask')
    napari.run()

    return viewer.layers['mask'].data


def segment_video(video_path, mask_path):
    # Read the video
    cap = cv2.VideoCapture(video_path)
    frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frameWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frameHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Create output video for the binary mask
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(mask_path, fourcc, fps, (frameWidth, frameHeight))
    fc = 0
    ret = True
    # Iterate over the video and produce the mask
    while (fc < frameCount and ret):
        print (fc)
        ret, frame_image = cap.read()
        mask = segment_frame(frame_image)
        filtered_mask = filter_regions(mask)
        # In first frame find the area to exclude in all frames and filter it out
        if fc == 0:
            area_to_exclude = exclude_area(filtered_mask.copy())
        filtered_mask[area_to_exclude != 0] = 0
        filtered_mask = filter_regions(filtered_mask)
        # Convert to 3 channels
        filtered_rgb = cv2.cvtColor(filtered_mask, cv2.COLOR_GRAY2BGR)
        writer.write(filtered_rgb)
        fc += 1
    writer.release()


def filter_regions(binary_mask, min_area=200, max_hole_area=20):
    """
    Detect connected regions in a binary mask and keep only those
    with area >= min_area.

    Parameters
    ----------
    binary_mask : ndarray
        2D binary mask (values 0 or 1).
    min_area : int
        Minimum area (in pixels) for a region to be kept.
    max_hole_area : int
        Maximum area (in pixels) of holes to fill inside regions.

    Returns
    -------
    filtered_mask : ndarray
        Binary mask containing only the kept regions.
    regions : list of skimage.measure._regionprops.RegionProperties
        Properties of the kept regions.
    """
    # Label connected components
    labeled_mask = measure.label(binary_mask, connectivity=2)
    # Get region properties
    regions = measure.regionprops(labeled_mask)
    # Create empty mask
    filled_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    kept_regions = []
    for region in regions:
        if region.area >= min_area:
            # Extract region mask
            region_mask = (labeled_mask == region.label)
            # Fill small holes inside the region
            region_mask_filled = morphology.remove_small_holes(region_mask, area_threshold=max_hole_area)
            filled_mask[region_mask_filled] = 1
            kept_regions.append(region)

    
    filled_mask[filled_mask != 0] = 255
    return filled_mask


def segment_frame(frame_image):
    img = cv2.cvtColor(frame_image, cv2.COLOR_BGR2GRAY)
    """
    # Contrast stretching
    p2, p98 = np.percentile(img, (1, 98))
    img = exposure.rescale_intensity(img, in_range=(p2, p98))
    #img = exposure.adjust_log(img, 1)
    #adjusted = cv2.convertScaleAbs(img, alpha=2, beta=0) 

    # Invert
    #img = cv2.bitwise_not(img)
    """
    # Segment
    ret, mask = cv2.threshold(img, 65, 255, cv2.THRESH_BINARY_INV)

    # Remove edges
    h, w = img.shape[:2]
    circle = np.zeros_like(img, dtype=np.uint8)
    cv2.circle(circle, (w // 2, h // 2), min(h, w) // 2, 255, -1)
    mask[circle != 255] = 0

    # Filter mask
    return mask


def assign_ids(curr_objects, prev_objects, last_seen, next_id, fc):
    # case code: assign case IDs
    assign_case = "" 
    if prev_objects:
        # Build distance matrix between current and previous centroids
        prev_positions = np.array([v[0] for v in prev_objects.values()])
        prev_ids = list(prev_objects.keys())
        curr_positions = np.array([c[0] for c in curr_objects])
        
        # Case 1: same number of objects → assign IDs by nearest
        if len(prev_positions) == len(curr_positions):
            # case code
            assign_case = "case1"

            dists = cdist(curr_positions, prev_positions)
            for i, ((pos, area, _)) in enumerate(curr_objects):
                j = np.argmin(dists[i])  # closest previous
                curr_objects[i] = (pos, area, prev_ids[j])
            #Case1_subcasea
            # if the id is the same for both regions reassign aleatorily
            if len(curr_objects) == 2 and curr_objects[0][2] == curr_objects[1][2]:
                #assign case code
                assign_case = "case1_subcaseA"
                # assign aleatorily and fix later
                # ids are usually 1 and 2 (so range 2)
                ids = [1,2]
                current_id = curr_objects[0][2]
                for i in ids:
                    if i != current_id:
                        new_id = i
                        # replace the whole tuple
                        pos, area, _ = curr_objects[0]
                        curr_objects[0] = (pos, area, new_id)
            

        # Case 2: different number of objects
        else:
            # Subcase 1: more than 2 current objects → keep only 2 biggest
            if len(curr_objects) > 2:
                # case code
                assign_case = "case2_subcase1"

                # sort by area descending
                curr_objects = sorted(curr_objects, key=lambda x: x[1], reverse=True)[:2]
                dists = cdist([c[0] for c in curr_objects], prev_positions)
                for i, ((pos, area, _)) in enumerate(curr_objects):
                    j = np.argmin(dists[i])
                    curr_objects[i] = (pos, area, prev_ids[j])

            # Subcase 2: only 1 current object - prev=2, curr=1
            elif len(curr_objects) == 1 and len(prev_objects) == 2:
                # case code
                #assign_case = "case2_subcase2"
                (pos, area, _) = curr_objects[0]
                prev_areas = [a for (_, a) in prev_objects.values()]
                total_prev_area = sum(prev_areas)

                # (a) if area ≈ double of single prev areas (≈ total prev area)
                if abs(area - total_prev_area) < 0.2 * total_prev_area:  # 20% toleranc
                    # case code
                    assign_case = "case2_subc2a"

                    # Split into 2 objects with same position, halved area
                    cx, cy = pos
                    new_area = area / 2
                    curr_objects = []
                    for oid in prev_objects.keys():
                        curr_objects.append(((cx, cy), new_area, oid))
                    

                # (b) otherwise → only one survives, assign best match
                else:
                    # case code
                    assign_case = "case2_subc2b"
                    prev_positions = np.array([v[0] for v in prev_objects.values()])
                    dists = cdist([pos], prev_positions)
                    j = np.argmin(dists[0])
                    best_id = list(prev_objects.keys())[j]
                    curr_objects[0] = (pos, area, best_id)

            # Subcase 3: missing one reappeared - prev=1, curr=2
            elif len(curr_objects) == 2 and len(prev_objects) == 1:
                # case code
                assign_case = "case2_subcase3"

                expected_ids = {1, 2}  # since we always expect IDs 1 and 2
                prev_id = list(prev_objects.keys())[0]
                missing_id = list(expected_ids - {prev_id})[0]  # the one that disappeared
                
                # If both were seen together recently (<5 frames ago)
                if (prev_id in last_seen and missing_id in last_seen and abs(last_seen[prev_id][0] - fc) <= 5 and abs(last_seen[missing_id][0] - fc) <= 5):
                    # Recover their last known positions
                    last_prev_pos = np.array(last_seen[prev_id][1]).reshape(1, -1)
                    last_missing_pos = np.array(last_seen[missing_id][1]).reshape(1, -1)
                    curr_positions = np.array([c[0] for c in curr_objects])
                    # Compute distances to last known positions
                    dists_prev = cdist(curr_positions, last_prev_pos)[:, 0]
                    dists_missing = cdist(curr_positions, last_missing_pos)[:, 0]
                    # Assign based on which is closer to which historical centroid
                    assigned = {}
                    if np.argmin(dists_prev) != np.argmin(dists_missing):
                        # Nice, no conflict
                        assigned[np.argmin(dists_prev)] = prev_id
                        assigned[np.argmin(dists_missing)] = missing_id
                    else:
                        # Conflict → break tie by choosing smaller distance first
                        if dists_prev[np.argmin(dists_prev)] < dists_missing[np.argmin(dists_missing)]:
                            assigned[np.argmin(dists_prev)] = prev_id
                            other_idx = 1 - np.argmin(dists_prev)
                            assigned[other_idx] = missing_id
                        else:
                            assigned[np.argmin(dists_missing)] = missing_id
                            other_idx = 1 - np.argmin(dists_missing)
                            assigned[other_idx] = prev_id

                    # Update curr_objects with chosen IDs
                    for i, (pos, area, _) in enumerate(curr_objects):
                        curr_objects[i] = (pos, area, assigned[i])

                else:
                    # Fallback: assign closest = prev_id, other = missing_id
                    prev_pos, _ = prev_objects[prev_id]
                    curr_positions = np.array([c[0] for c in curr_objects])
                    prev_pos = np.array(prev_pos).reshape(1, -1)
                    dists = cdist(curr_positions, prev_pos)
                    closest_idx = np.argmin(dists[:, 0])
                    for i, (pos, area, _) in enumerate(curr_objects):
                        if i == closest_idx:
                            curr_objects[i] = (pos, area, prev_id)
                        else:
                            curr_objects[i] = (pos, area, missing_id)

            # Subcase 4: prev=1, curr=1 → keep same ID
            elif len(curr_objects) == 1 and len(prev_objects) == 1:
                # case code
                assign_case = "case2_subcase4"

                (pos, area, _) = curr_objects[0]
                prev_id = list(prev_objects.keys())[0]
                curr_objects[0] = (pos, area, prev_id)

            # Fallback: assign new IDs
            else:
                # case code
                assign_case = "case2_fallback_newIDs"
                for i, (pos, area, _) in enumerate(curr_objects):
                    curr_objects[i] = (pos, area, next_id)
                    next_id += 1

    else:
        # case code
        assign_case = "last_else"
        # First frame → assign new IDs
        for i, (pos, area, _) in enumerate(curr_objects):
            curr_objects[i] = (pos, area, next_id)
            next_id += 1
    
    return curr_objects, prev_objects, last_seen, next_id, assign_case

def extract_trajectories(mask_path, maskid_path, csv_path, csv_path_cases, max_move_factor=0.5):
    """
    Track objects in a binary video.
    
    Parameters
    ----------
    mask_path : string
        path fro the 3D binary array of shape (frames, height, width).
    csv_path : str
        Output CSV path.
    max_move_factor : float
        Fraction of object size allowed for movement.
    
    Returns
    -------
    trajectories : list of dict
        Each dict = {"frame": f, "id": id, "x": cx, "y": cy, "area": area}
    """
    print (f'Extracting trajectories...')

    cap = cv2.VideoCapture(mask_path)
    print (mask_path)
    frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fc = 0 
    ret = True

    frameWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frameHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Create output video for the binary mask
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    video_writer = cv2.VideoWriter(maskid_path, fourcc, fps, (frameWidth, frameHeight))
    
    next_id = 1
    prev_objects = {}  # id -> centroid
    last_seen = {}   # id -> (frame_index, last_position)

    # for testing add fc_stop
    
    fc_stop = 3000

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "x", "y", "area"])  # header

        # writer to save csv_path_cases
        with open (csv_path_cases, mode="w", newline="") as f2:
            writer2 = csv.writer(f2)
            writer2.writerow(["frame", "case"])  # header
        
        print (frameCount)
        print (ret)
        
        # Iterate over the video and produce the mask
        while (fc < frameCount and ret and fc < fc_stop):
            print('fc '+str(fc))
            ret, frame_image = cap.read()
            frame_image = cv2.cvtColor(frame_image, cv2.COLOR_BGR2GRAY)

            # Label objects
            labeled = measure.label(frame_image)
            props = measure.regionprops(labeled)
            
            # Define current objects to assign ids to
            curr_objects = []
            for p in props:
                cy, cx = p.centroid   # (row, col)
                area = p.area
                curr_objects.append(((cx, cy), area, None))  # (position, area, id)

            curr_objects, prev_objects, last_seen, next_id, assign_case = assign_ids(curr_objects, prev_objects, last_seen, next_id, fc)
            
            # save case csv
            with open(csv_path_cases, mode="a", newline="") as f2:
                writer2 = csv.writer(f2)
                writer2.writerow([fc, assign_case])  # Write frame count and case

            # Save trajectories
            row = [fc]
            draw_frame = cv2.cvtColor(frame_image, cv2.COLOR_GRAY2BGR)
            for (pos, area, oid) in curr_objects:
                cx, cy = pos
                row.extend([oid, cx, cy, area])
                # Write id and frame count in frame
                label = f"id:{oid}"
                draw_frame = cv2.putText(draw_frame, label, (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2, cv2.LINE_AA)
                # Write a static label to indicate the fc id
                label = f"fc:{fc}"
                position = (frameWidth - 120, 30)  # Adjust as needed for your frame size
                draw_frame = cv2.putText(draw_frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2, cv2.LINE_AA)

            writer.writerow(row)

            # Update prev_objects
            prev_objects = {oid: (pos, area) for (pos, area, oid) in curr_objects}
            for (pos, area, oid) in curr_objects:
                last_seen[oid] = (fc, pos) 

            # Save frame in new ids' mask
            video_writer.write(draw_frame)

            fc += 1
    
    video_writer.release()
    video_parameters = (frameCount, frameWidth, frameHeight, fps)

    return last_seen, video_parameters

def get_dict_from_csv (csv_path):
    """
    Convert csv trajectories to a dictionary
    """
    traj_dict = {}
    with open(csv_path, mode="r", newline="") as f_traj:
        reader = csv.reader(f_traj)
        header = next(reader)[:5]  # Get column names
        for row in reader:
            fc = row[0]
            inner_dict = {}
            # Start from index 1, step by 4 (id, x, y, area)
            for i in range(1, len(row), 4):
                if i+3 < len(row):
                    oid = row[i]
                    cx = row[i+1]
                    cy = row[i+2]
                    area = row[i+3]
                    inner_dict[oid] = {'x': cx, 'y': cy, 'area': area}
            traj_dict[fc] = inner_dict
    return traj_dict

def fix_case1_subcA (traj_dict, csv_path_cases):
    """
    Corrects trajectories for frames labeled as 'case1_subcaseA', where two objects have been assigned the same ID
    due to proximity or overlap, and reassigns IDs based on spatial matching.

    Parameters
    ----------
    traj_dict : dict
        Dictionary of trajectories, where each key is a frame number and each value is a dict of object data:
        {frame: {id: {'x': x, 'y': y, 'area': area}}}
    csv_path_cases : str
        Path to the CSV file containing frame-by-frame case labels.

    Returns
    -------
    fix_dict : dict
        Dictionary of corrected trajectories, with IDs reassigned for 'case1_subcaseA' frames.
        For other frames, the original trajectory data is preserved.

    Method
    ------
    - Iterates through the case CSV.
    - For frames labeled 'case1', stores the previous frame's object data.
    - For frames labeled 'case1_subcaseA':
        - Computes the distance matrix between previous and current object positions.
        - Uses the Hungarian algorithm to optimally assign previous IDs to current objects.
        - Stores the corrected object data in the output dictionary.
    - For all other cases, copies the original trajectory data.
    """
    # start and empty dict to store data
    fix_dict = {}

    with open (csv_path_cases, mode="r", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header row
        found_case1_subcA = False
        for row in reader:
            fc = row[0]
            case = row[1]
            # Find the case
            if case=='case1':
                fc_case1 = fc
                data_prev = traj_dict[fc_case1]

                # add row
                fix_dict[fc_case1] = data_prev

            elif case == "case1_subcaseA":
            
                found_case1_subcA = True
                # Get the frame count
                case_fc = fc
                data = traj_dict[case_fc]

                # Build arrays of coordinates
                prev_coords = np.array([[float(obj['x']), float(obj['y'])] for obj in data_prev.values()])
                curr_coords = np.array([[float(obj['x']), float(obj['y'])] for obj in data.values()])

                # Compute distance matrix
                assigned_data = {}
                dist_matrix = cdist(curr_coords, prev_coords)
                row_ind, col_ind = linear_sum_assignment(dist_matrix)
                assigned_data = {}
                prev_ids = list(data_prev.keys())
                curr_ids = list(data.keys())

                for i, j in zip(row_ind, col_ind):
                     assigned_id = prev_ids[j]
                     curr_id = curr_ids[i]
                     assigned_data[assigned_id] = data[curr_id]
                
                #add row
                fix_dict[case_fc] = assigned_data
            else:
                fix_dict[fc] = traj_dict[fc]
        #print (fix_dict['490'])
      
        return fix_dict
                   
def fix_case2_subc2A (fix_dict, csv_path_cases):
    """

    """""
    # start and empty dict to store data
    fix_dict2 = {}

    found_case2_subc2a = False
    with open (csv_path_cases, mode="r", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header row
        found_case1_subcA = False
        for row in reader:
            fc = row[0]
            case = row[1]

            # Find the case the first time the case appears in a streak
            if not found_case2_subc2a and case == "case2_subc2a":
                first_fc = int(fc)
                prev_frame = first_fc - 1
                prev_frame = str(prev_frame)

                print(f"Found case2_subc2a at frame {first_fc}")
                found_case2_subc2a = True

                # Get the data for the last correct frame
                data = fix_dict[str(prev_frame)]

                # Build arrays of coordinates
                prev_coords = [
                    [float(data['1']['x']), float(data['1']['y'])],
                    [float(data['2']['x']), float(data['2']['y'])]
                ]
                prev_coords = np.array(prev_coords)
                print (prev_coords)
            
            # Find the next time the frame is not case2_subc2a
            elif found_case2_subc2a and case != "case2_subc2a":
                last_fc = str(fc)
                found_case2_subc2a = False
                # store the data as it is for this frame
                fix_dict2[last_fc] = fix_dict[last_fc]
                data = fix_dict[last_fc]
                                
                # Build arrays of coordinates
                # it has to be 'manual' cause dict do not preserve order of keys
                next_coords = [
                    [float(data['1']['x']), float(data['1']['y'])],
                    [float(data['2']['x']), float(data['2']['y'])]
                ]
                next_coords = np.array(next_coords)
                # Substract the coordinates
                df_coords = next_coords - prev_coords
                print (df_coords)

                # Compute displacement per frame
                num_frames = int(last_fc) - int(first_fc)+1
                df_coords_per_frame = df_coords / num_frames

                count =1
                for i in range (first_fc, int(last_fc)): # we do not include last cause is already correct
                    frame = str(i)
                    print (frame)
                    
                    curr_coords = prev_coords + df_coords_per_frame * count

                    # unpack the obtained values, add existing areas
                    x1, y1 = curr_coords[0]
                    x2, y2 = curr_coords[1]
                    area_1 = fix_dict[frame]['1']['area']
                    area_2 = fix_dict[frame]['2']['area']

                    # create dict row
                    fix_dict2[frame] = {
                        '1': {'x': x1, 'y': y1, 'area': area_1},
                        '2': {'x': x2, 'y': y2, 'area': area_2}
                    }
                    count += 1
            else:
                # for correct cases we just copy the values
                fix_dict2[fc] = fix_dict[fc]
        return fix_dict2
                
def refine_trajectories (csv_path,csv_path_cases, last_seen, csv_path_refined):
    """
    """
    # Transform trajectories csv into a dict
    traj_dict = get_dict_from_csv(csv_path)
    
    # Fix trajectories for different cases
    fix_dict =fix_case1_subcA(traj_dict, csv_path_cases)
    fix_dict2 =fix_case2_subc2A (fix_dict, csv_path_cases)
    # should refix first case 1 after this other cases...
    # indeed not only first but all of them...
    # i think we should reassign all the cases in the first place in the assign ids function...



    # Save the refined trajectories to a new CSV
    with open(csv_path_refined, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "x", "y", "area"])  # header
        for fc in sorted(fix_dict2.keys(), key=lambda x: int(x)):
            row = [fc]
            for oid in ['1', '2']:
                if oid in fix_dict2[fc]:
                    obj = fix_dict2[fc][oid]
                    row.extend([oid, obj['x'], obj['y'], obj['area']])
            writer.writerow(row)
    return fix_dict2                                   

def tracks_graph(fix_dict2, video_parameters, figures_path, name):
    """
    Visualize trajectories using matplotlib.
    """
    print('Visualizing trajectories...')
    frameCount, frameWidth, frameHeight, fps = video_parameters
    print (frameCount, frameWidth, frameHeight, fps)

    # Plot for ID1
    plt.figure()
    x1, y1, frames= [], [], []
    for fc in sorted(fix_dict2.keys(), key=lambda x: int(x)):
        frame = [fc]
        if '1' in fix_dict2[fc]:
            obj = fix_dict2[fc]['1']
            x1.append(float(obj['x']))
            y1.append(float(obj['y']))
            frames.append(int(fc))
    plt.plot(x1, y1, marker='o', label='ID 1',alpha=0.5, color='darkorchid')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Trajectory of Object ID 1')
    plt.xlim(0, frameWidth)
    plt.ylim(frameHeight, 0)  # set axis and invert
    plt.legend()
    plt.savefig(os.path.join(figures_path, f'{name}trajectory_id1.png'), dpi=300) # save figure
    plt.show()

    # Plot for ID1
    plt.figure()
    x2, y2, frames= [], [], []
    for fc in sorted(fix_dict2.keys(), key=lambda x: int(x)):
        frame = [fc]
        if '2' in fix_dict2[fc]:
            obj = fix_dict2[fc]['2']
            x2.append(float(obj['x']))
            y2.append(float(obj['y']))
            frames.append(int(fc))
    plt.plot(x2, y2, marker='o', label='ID 2',alpha=0.5, color='goldenrod')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Trajectory of Object ID 2')
    plt.xlim(0, frameWidth)
    plt.ylim(frameHeight, 0)  # set axis and invert
    plt.legend()
    plt.savefig(os.path.join(figures_path, f'{name}trajectory_id2.png'), dpi=300) # save figure
    plt.show()

    plt.figure()
    for oid in ['1', '2']:
        x = []
        y = []
        frames = []
        for fc in sorted(fix_dict2.keys(), key=lambda x: int(x)):
            frame = [fc]
            if oid in fix_dict2[fc]:
                obj = fix_dict2[fc][oid]
                x.append(float(obj['x']))
                y.append(float(obj['y']))
                frames.append(int(fc))
        color = 'darkorchid' if oid == '1' else 'goldenrod'
        plt.plot(x, y, marker='o', label=f'ID {oid}',alpha=0.5, color=color)
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Object Trajectories')
    plt.legend()
    plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates
    plt.xlim(0, frameWidth)
    plt.ylim(frameHeight, 0)
    plt.savefig(os.path.join(figures_path, f'{name}trajectory_both.png'), dpi=300) # save figure
    plt.show()

def compute_locomotion_parameters (fix_dict2, video_parameters, figures_path, name):
    """
    We should filter out what is movement and what is not: just a simple change in the center of mass due to segmentation.
    """
    
    frameCount, frameWidth, frameHeight, fps = video_parameters

    # Compute and plot speed for each ID
    for oid in ['1', '2']:
        speeds = []
        times = []
        cumulative_distance = [0]
        total_distance = 0
        prev_x, prev_y = None, None
        for fc in sorted(fix_dict2.keys(), key=lambda x: int(x)):
            if oid in fix_dict2[fc]:
                obj = fix_dict2[fc][oid]
                curr_x = float(obj['x'])
                curr_y = float(obj['y'])
                if prev_x is not None and prev_y is not None:
                    dist = np.sqrt((curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2)
                    # establish min movement threshold
                    # established manually from visual inspection of trajectories
                    min_move = 0.7
                    # filter out small movements
                    if dist >= min_move:
                        # compute cumulative distance
                        total_distance += dist
                        cumulative_distance.append(total_distance)
                        """
                        #compute speed
                        speed = dist * fps  # pixels per second
                        speeds.append(speed)
                        times.append(int(fc) / fps)  # time in seconds
                        """
                    else:
                        # sum to cumulative distance the last value again
                        dist = 0
                        total_distance += dist
                        cumulative_distance.append(total_distance)


                prev_x, prev_y = curr_x, curr_y
        
        # Plot cumulative distance over time
        plt.figure()
        plt.plot([i for i in range(len(cumulative_distance))], cumulative_distance, marker='o', label=f'ID {oid}', alpha=0.7)
        plt.xlabel('Time (s)')
        plt.ylabel('Cumulative Distance (px)')
        plt.title(f'Cumulative Distance over Time for Object ID {oid}')
        plt.legend()
        plt.xlim(0, frameCount)
        plt.ylim(0, max(cumulative_distance)+ 1000)
        plt.savefig(os.path.join(figures_path, f'{name}cumulative_distance_id{oid}.png'), dpi=300)  # save figure
        plt.show()

def main():
    for name in ['arena1', 'arena2', 'arena3']:
        print(f'Processing {name}...')
        video_path = '/Users/claudiasalatcanela/Documents/arianna_collab/agressive-drosophila-data/avis/'+name+'.avi'
        results_path = '/Users/claudiasalatcanela/Documents/arianna_collab/agressive-drosophila-data/avis/results'
        os.makedirs(results_path, exist_ok=True)
        figures_path = os.path.join(results_path, 'figures')
        os.makedirs(figures_path, exist_ok=True)

        # Define mask path
        mask_path = os.path.join(results_path, f"{name}_mask.avi")
        maskid_path = os.path.join(results_path, f"{name}_ids_mask.avi")
        csv_path = os.path.join(results_path, f"{name}_traj.csv")
        csv_path_cases = os.path.join(results_path, f"{name}_traj_cases.csv")   
        csv_path_refined = os.path.join(results_path, f"{name}_traj_refined.csv")

        if not os.path.exists(mask_path):
            segment_video(video_path, mask_path)
        
       
        last_seen, video_parameters = extract_trajectories(mask_path, maskid_path, csv_path, csv_path_cases)
        # when it works add it inside extract trajectories
        fixed_dict2= refine_trajectories (csv_path,csv_path_cases, last_seen, csv_path_refined)
        # Results visualization
        tracks_graph(fixed_dict2, video_parameters, figures_path, name)
        compute_locomotion_parameters (fixed_dict2, video_parameters, figures_path, name)

            


if __name__ == '__main__':
    print()
    print('############### AGGRESSIONS ANALYSIS ###############')
    
    main()
    
    print('#######################################################')
    print()