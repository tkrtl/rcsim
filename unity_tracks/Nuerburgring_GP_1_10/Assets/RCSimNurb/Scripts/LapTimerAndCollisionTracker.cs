using UnityEngine;

namespace RCSimNurb
{
    /// <summary>
    /// Tracks laps, sector/lap timing, barrier collisions, and displays a compact
    /// dark-motorsport telemetry overlay inside Unity Play mode.
    /// </summary>
    public class LapTimerAndCollisionTracker : MonoBehaviour
    {
        public float startGateHalfWidthM = 3.5f;
        public float minLapTimeSec = 15.0f;
        public bool showHud = true;

        public AckermannCarController car;
        public AutoDriveSensorBridge bridge;

        public int LapCount { get; private set; }
        public float CurrentLapTime { get; private set; }
        public float LastLapTime { get; private set; }
        public float BestLapTime { get; private set; } = float.PositiveInfinity;
        public int CollisionCount { get; private set; }

        private float _prevZ;
        private float _lastCollisionTime = -10f;
        private bool _initialized;

        private void Start()
        {
            if (car == null) car = GetComponent<AckermannCarController>();
            if (bridge == null) bridge = GetComponent<AutoDriveSensorBridge>();
            _prevZ = transform.position.z;
            _initialized = true;
        }

        public void ResetTimer()
        {
            CurrentLapTime = 0f;
            CollisionCount = 0;
            _prevZ = transform.position.z;
        }

        private void Update()
        {
            if (!_initialized) return;
            CurrentLapTime += Time.deltaTime;
            float z = transform.position.z;
            float x = transform.position.x;

            // Cross Start/Finish plane z = 0 moving forward (+Z) near start straight
            if (_prevZ < 0f && z >= 0f && Mathf.Abs(x) <= startGateHalfWidthM && CurrentLapTime >= minLapTimeSec)
            {
                LapCount++;
                LastLapTime = CurrentLapTime;
                if (LastLapTime < BestLapTime) BestLapTime = LastLapTime;
                CurrentLapTime = 0f;
            }
            _prevZ = z;
        }

        private static readonly string[] CollisionTokens =
        {
            "Barrier", "Wall", "Gantry", "Billboard", "Tree",
            "TireStack", "Grandstand", "Pole", "Cone", "PitWall",
        };

        private void OnCollisionEnter(Collision collision)
        {
            if (collision == null || collision.gameObject == null) return;
            string n = collision.gameObject.name;
            bool isObstacle = false;
            for (int i = 0; i < CollisionTokens.Length; i++)
            {
                if (n.Contains(CollisionTokens[i]))
                {
                    isObstacle = true;
                    break;
                }
            }
            if (!isObstacle) return;
            if (Time.unscaledTime - _lastCollisionTime < 0.75f) return;
            _lastCollisionTime = Time.unscaledTime;
            CollisionCount++;
        }

        private void OnGUI()
        {
            if (!showHud) return;
            GUI.Box(new Rect(14, 14, 320, 178), "RC Sim — Nürburgring GP (1:10)");
            float spd = car != null ? car.CurrentForwardSpeedMps : 0f;
            float thr = car != null ? car.commandedThrottle : 0f;
            float str = car != null ? car.commandedSteering : 0f;
            string status = bridge != null ? bridge.StatusText : "Manual";
            string bestStr = float.IsInfinity(BestLapTime) ? "--.-- s" : $"{BestLapTime:F2} s";
            string lastStr = LastLapTime <= 0f ? "--.-- s" : $"{LastLapTime:F2} s";

            GUI.Label(new Rect(26, 40, 296, 20), $"Bridge: {status}");
            GUI.Label(new Rect(26, 60, 296, 20), $"Speed: {spd:F2} m/s  |  Thr: {thr:+0.00;-0.00}  Str: {str:+0.00;-0.00}");
            GUI.Label(new Rect(26, 80, 296, 20), $"Lap: {LapCount + 1}  |  Time: {CurrentLapTime:F2} s");
            GUI.Label(new Rect(26, 100, 296, 20), $"Last: {lastStr}  |  Best: {bestStr}");
            GUI.Label(new Rect(26, 120, 296, 20), $"Barrier Hits: {CollisionCount}  |  Mode: {(bridge != null && bridge.strictBlindMode ? "BLIND (0 GT)" : "POSE")}");
            if (GUI.Button(new Rect(26, 148, 130, 28), "Reset Car"))
            {
                if (car != null) car.ResetPose();
                ResetTimer();
            }
            if (bridge != null && GUI.Button(new Rect(166, 148, 148, 28), bridge.sendCamera ? "Cam: ON" : "Cam: OFF"))
            {
                bridge.sendCamera = !bridge.sendCamera;
            }
        }
    }
}
