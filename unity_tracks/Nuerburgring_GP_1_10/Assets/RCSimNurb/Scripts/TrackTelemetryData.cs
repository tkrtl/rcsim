using System;

namespace RCSimNurb
{
    [Serializable]
    public class TrackTelemetryRoot
    {
        public string trackName;
        public float scale;
        public float totalLengthM;
        public float minWidthM;
        public float maxWidthM;
        public float maxAbsCurvature;
        public float minCornerRadiusM;
        public int numPoints;
        public TrackWaypoint[] waypoints;
    }

    [Serializable]
    public class TrackWaypoint
    {
        public int idx;
        public float s_m;
        public float x_m;
        public float y_elev_m;
        public float z_m;
        public float heading_rad;
        public float curvature_1pm;
        public float raw_w_left_m;
        public float raw_w_right_m;
        public float w_left_m;
        public float w_right_m;
        public float total_width_m;
        public float left_x;
        public float left_z;
        public float right_x;
        public float right_z;
        public float v_ref_mps;
        public int sector;
    }
}
