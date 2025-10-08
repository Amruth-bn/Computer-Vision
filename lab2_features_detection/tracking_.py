import cv2
import numpy as np


def main():
    orb = cv2.ORB_create()  # ORB keypoints detector
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)  # keypoints matcher
    src_keypts, src_desc, src_frame = list(), list(), np.array([])

    # Hard-coded bounding box in the first frame
    row, col, h, w = 38, 38, 170, 160  # (row, col) = top-left corner; h = height, w = width

    # Define the four corner coordinates of the bounding box
    bbox = np.float32([
        [col, row],           # Top-left
        [col + w, row],       # Top-right
        [col + w, row + h],   # Bottom-right
        [col, row + h]        # Bottom-left
    ]).reshape(-1, 1, 2)  # Reshape to make it compatible with cv2.perspectiveTransform

    # Open video
    cap = cv2.VideoCapture('video1.mp4')

    last_tracked_frame = None  # To store the last successfully tracked frame

    # Main loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print('Video has ended. Exiting...')
            break

        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not src_keypts:
            # First frame: compute source keypoints and descriptors
            mask = np.zeros(gray_frame.shape, dtype=np.uint8)
            mask[row: row + h, col: col + w] = 1  # Define mask inside the bounding box

            src_keypts, src_desc = orb.detectAndCompute(gray_frame, mask)
            src_frame = cv2.polylines(frame.copy(), [np.int32(bbox)], True, 255, 3, cv2.LINE_AA)

            # Show source frame
            cv2.imshow("Source Frame", src_frame)
            cv2.waitKey(500)  # Wait for a short time to display
            continue  # Skip the code below for the first frame

        # Find keypoints and descriptors in the current frame
        keypts, desc = orb.detectAndCompute(gray_frame, None)

        if desc is None or len(desc) == 0:
            print("No descriptors found, skipping frame.")
            continue

        # Match keypoints using their descriptors
        matches = matcher.match(src_desc, desc)

        if len(matches) < 4:  # Need at least 4 matches to estimate homography
            print("Not enough matches found, skipping frame.")
            continue

        # Organize matched key points into matrices
        matched_src_pts = np.float32([src_keypts[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        matched_pts = np.float32([keypts[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # Estimate homography using RANSAC
        M, inliers = cv2.findHomography(matched_src_pts, matched_pts, cv2.RANSAC, 5.0)

        if M is None:
            print("Homography computation failed, skipping frame.")
            continue

        # Map bounding box from the first frame to the current frame
        current_bbox = cv2.perspectiveTransform(bbox, M)

        # Display results
        draw_params = dict(matchColor=(0, 255, 0),  # Draw matches in green color
                           singlePointColor=None,
                           matchesMask=inliers.ravel().tolist(),  # Draw only inliers
                           flags=2)

        frame = cv2.polylines(frame, [np.int32(current_bbox)], True, 255, 3, cv2.LINE_AA)
        im_match = cv2.drawMatches(src_frame, src_keypts, frame, keypts, matches, None, **draw_params)

        # Store the last successfully tracked frame
        last_tracked_frame = frame.copy()

        cv2.imshow('matches', im_match)
        cv2.imshow("Source Frame", src_frame)  # Keep showing the source frame
        if cv2.waitKey(50) & 0xFF == ord('q'):  # Press "q" to quit
            break

    # Save the last tracked frame as an image
    if last_tracked_frame is not None:
        cv2.imwrite('tracked_output.png', last_tracked_frame)
        print("Tracked frame saved as 'tracked_output.png'")

    # Cleanup
    cv2.destroyAllWindows()
    cap.release()


if __name__ == '__main__':
    main()
