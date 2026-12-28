using System;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using UnityEngine;

namespace RCSimNurb
{
    /// <summary>
    /// 1080-ray +/-135 deg 2D LiDAR matching ROS REP-103 and AutoDRIVE GZIP+Base64 wire format.
    ///   idx 0    = -135 deg ROS (RIGHT, Unity +135 deg yaw)
    ///   idx 540  =    0 deg ROS (FWD,   Unity    0 deg yaw)
    ///   idx 1079 = +135 deg ROS (LEFT,  Unity -135 deg yaw)
    /// </summary>
    public class Lidar2DSensor : MonoBehaviour
    {
        public int numRays = 1080;
        public float fovDeg = 270f;
        public float maxRangeM = 10f;
        public float minRangeM = 0.05f;
        public float noiseStdM = 0.015f;
        [Range(0f, 0.2f)] public float dropoutProb = 0.005f;
        public LayerMask hitMask = ~0;
        public bool drawGizmos = true;

        public float[] LatestRanges { get; private set; }
        private StringBuilder _sb;
        private System.Random _rng;

        private void Awake()
        {
            LatestRanges = new float[Mathf.Max(32, numRays)];
            _sb = new StringBuilder(numRays * 7);
            _rng = new System.Random(42);
        }

        public float[] Scan()
        {
            int n = Mathf.Max(32, numRays);
            if (LatestRanges == null || LatestRanges.Length != n)
            {
                LatestRanges = new float[n];
            }

            Vector3 origin = transform.position;
            Vector3 up = transform.up;
            Vector3 fwd = transform.forward;
            float halfFov = 0.5f * fovDeg;

            for (int i = 0; i < n; i++)
            {
                float t = i / (float)(n - 1);
                float rosAngleDeg = -halfFov + fovDeg * t;
                // Unity Y-up left-handed: positive angle turns RIGHT, negative turns LEFT
                float unityYawDeg = -rosAngleDeg;
                Vector3 dir = Quaternion.AngleAxis(unityYawDeg, up) * fwd;

                float range = maxRangeM;
                if (Physics.Raycast(origin, dir, out RaycastHit hit, maxRangeM, hitMask, QueryTriggerInteraction.Ignore))
                {
                    range = hit.distance;
                    if (noiseStdM > 0f)
                    {
                        range += NextGaussian() * noiseStdM;
                    }
                    if (dropoutProb > 0f && _rng.NextDouble() < dropoutProb)
                    {
                        range = maxRangeM;
                    }
                }
                LatestRanges[i] = Mathf.Clamp(range, minRangeM, maxRangeM);
            }
            return LatestRanges;
        }

        public string EncodeGzipBase64(float[] ranges)
        {
            if (_sb == null) _sb = new StringBuilder(ranges.Length * 7);
            _sb.Clear();
            var inv = CultureInfo.InvariantCulture;
            for (int i = 0; i < ranges.Length; i++)
            {
                if (i > 0) _sb.Append('\n');
                _sb.Append(ranges[i].ToString("F3", inv));
            }
            byte[] utf8 = Encoding.UTF8.GetBytes(_sb.ToString());
            using (var ms = new MemoryStream())
            {
                using (var gz = new GZipStream(ms, System.IO.Compression.CompressionLevel.Fastest, true))
                {
                    gz.Write(utf8, 0, utf8.Length);
                }
                return Convert.ToBase64String(ms.ToArray());
            }
        }

        private float NextGaussian()
        {
            double u1 = 1.0 - _rng.NextDouble();
            double u2 = 1.0 - _rng.NextDouble();
            return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2));
        }

        private void OnDrawGizmos()
        {
            if (!drawGizmos || LatestRanges == null || LatestRanges.Length < 10) return;
            Vector3 origin = transform.position;
            int step = Mathf.Max(1, LatestRanges.Length / 72);
            float halfFov = 0.5f * fovDeg;
            for (int i = 0; i < LatestRanges.Length; i += step)
            {
                float rosAngleDeg = -halfFov + fovDeg * (i / (float)(LatestRanges.Length - 1));
                Vector3 dir = Quaternion.AngleAxis(-rosAngleDeg, transform.up) * transform.forward;
                float r = LatestRanges[i];
                Gizmos.color = r < 1.2f ? Color.red : (r < 3.0f ? Color.yellow : new Color(0f, 0.85f, 1f, 0.45f));
                Gizmos.DrawLine(origin, origin + dir * r);
            }
        }
    }
}
