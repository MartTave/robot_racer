# TODO
# Detection ingestion: queue from vision worker

# Control loop: compute error:
# front error (how far we are from the desired position) => sets the speed
# side error (how far from the center is the detected bounding box center) => sets the steering


# detections -> queue -> kalman filter (or other error correction) -> control loop

