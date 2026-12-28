using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace RCSimNurb
{
    /// <summary>
    /// Zero-dependency pure C# ClientWebSocket bridge speaking Engine.IO v3 / Socket.IO v2
    /// directly to autodrive_direct_bridge.py (ws://127.0.0.1:4567/socket.io/?EIO=3&transport=websocket).
    ///
    /// STRICT BLIND MODE (default true):
    ///   Sends V1 Position = "0 0 0" and V1 Orientation Quaternion = "0 0 0 1" so zero
    ///   ground-truth pose or track data ever reaches the Python autonomous racing stack.
    /// </summary>
    public class AutoDriveSensorBridge : MonoBehaviour
    {
        [Header("Server Connection")]
        public string host = "127.0.0.1";
        public int port = 4567;
        public float sendRateHz = 30f;
        public bool sendCamera = true;
        public float watchdogTimeoutSec = 0.35f;

        [Header("Blind Test Discipline")]
        [Tooltip("When true, zero ground-truth position/quaternion is transmitted to Python.")]
        public bool strictBlindMode = true;

        [Header("References")]
        public AckermannCarController car;
        public Lidar2DSensor lidar;
        public FrontCameraSensor frontCamera;
        public LapTimerAndCollisionTracker lapTracker;

        public bool IsConnected => _socketOpen;
        public string StatusText { get; private set; } = "Disconnected";
        public int FramesSent { get; private set; }
        public int CommandsReceived { get; private set; }

        private ClientWebSocket _ws;
        private CancellationTokenSource _cts;
        private Task _workerTask;
        private volatile bool _socketOpen;
        private volatile bool _handshakeReady;
        private volatile bool _sendBusy;
        private readonly ConcurrentQueue<string> _incomingQueue = new ConcurrentQueue<string>();

        private float _nextSendTime;
        private float _nextLogTime = 3.0f;
        private float _lastCmdTime = -10f;
        private float _prevLateralSpeed;
        private bool _pendingReset;

        private void Awake()
        {
            Application.runInBackground = true;
        }

        private void Start()
        {
            if (car == null) car = GetComponent<AckermannCarController>();
            if (lidar == null) lidar = GetComponentInChildren<Lidar2DSensor>();
            if (frontCamera == null) frontCamera = GetComponentInChildren<FrontCameraSensor>();
            if (lapTracker == null) lapTracker = GetComponent<LapTimerAndCollisionTracker>();
            StartConnectionLoop();
        }

        private void StartConnectionLoop()
        {
            _cts = new CancellationTokenSource();
            var token = _cts.Token;
            _workerTask = Task.Run(() => ConnectionLoopAsync(token), token);
        }

        private async Task ConnectionLoopAsync(CancellationToken token)
        {
            var uri = new Uri($"ws://{host}:{port}/socket.io/?EIO=3&transport=websocket");
            while (!token.IsCancellationRequested)
            {
                try
                {
                    StatusText = $"Connecting {host}:{port}...";
                    _ws = new ClientWebSocket();
                    await _ws.ConnectAsync(uri, token).ConfigureAwait(false);
                    _socketOpen = true;
                    _handshakeReady = false;
                    StatusText = "Connected (awaiting EIO)";
                    await ReceiveLoopAsync(_ws, token).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    StatusText = $"Waiting for Python bridge ({ex.GetType().Name})";
                }
                finally
                {
                    _socketOpen = false;
                    _handshakeReady = false;
                    if (_ws != null)
                    {
                        try { _ws.Dispose(); } catch { }
                        _ws = null;
                    }
                }
                if (!token.IsCancellationRequested)
                {
                    try { await Task.Delay(1000, token).ConfigureAwait(false); }
                    catch (OperationCanceledException) { break; }
                }
            }
            StatusText = "Stopped";
        }

        private async Task ReceiveLoopAsync(ClientWebSocket ws, CancellationToken token)
        {
            var buffer = new byte[65536];
            var sb = new StringBuilder();
            while (ws.State == WebSocketState.Open && !token.IsCancellationRequested)
            {
                sb.Clear();
                WebSocketReceiveResult result;
                do
                {
                    result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                    if (result.MessageType == WebSocketMessageType.Close) return;
                    sb.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
                }
                while (!result.EndOfMessage);

                string msg = sb.ToString();
                if (msg.Length == 0) continue;

                if (msg.StartsWith("0{", StringComparison.Ordinal))
                {
                    _handshakeReady = true;
                    StatusText = strictBlindMode ? "Live (STRICT BLIND)" : "Live (with Pose)";
                }
                else if (msg == "40")
                {
                    _handshakeReady = true;
                    StatusText = strictBlindMode ? "Live (STRICT BLIND)" : "Live (with Pose)";
                }
                else if (msg.StartsWith("2", StringComparison.Ordinal))
                {
                    // Engine.IO ping -> pong
                    string pong = "3" + msg.Substring(1);
                    await SendRawAsync(ws, pong, token).ConfigureAwait(false);
                }
                else if (msg.StartsWith("42", StringComparison.Ordinal))
                {
                    _incomingQueue.Enqueue(msg.Substring(2));
                }
            }
        }

        private static async Task SendRawAsync(ClientWebSocket ws, string text, CancellationToken token)
        {
            if (ws == null || ws.State != WebSocketState.Open) return;
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            await ws.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, token).ConfigureAwait(false);
        }

        private void Update()
        {
            while (_incomingQueue.TryDequeue(out string jsonEvt))
            {
                ParseBridgeCommand(jsonEvt);
            }

            if (_pendingReset)
            {
                _pendingReset = false;
                if (car != null) car.ResetPose();
                if (lapTracker != null) lapTracker.ResetTimer();
            }

            if (car != null && car.externalControlActive && (Time.unscaledTime - _lastCmdTime) > watchdogTimeoutSec)
            {
                // Dead-man watchdog: hold safe brake when bridge stalls
                car.commandedThrottle = 0f;
                car.commandedSteering = 0f;
                if (!_socketOpen) car.externalControlActive = false;
            }

            if (!_socketOpen || !_handshakeReady || _sendBusy || _ws == null || _ws.State != WebSocketState.Open)
                return;

            float period = 1f / Mathf.Max(5f, sendRateHz);
            if (Time.unscaledTime < _nextSendTime) return;
            _nextSendTime = Time.unscaledTime + period;

            string pkt = BuildBridgePacket();
            _sendBusy = true;
            var wsRef = _ws;
            var tok = _cts != null ? _cts.Token : CancellationToken.None;
            Task.Run(async () =>
            {
                try { await SendRawAsync(wsRef, pkt, tok).ConfigureAwait(false); }
                catch { }
                finally { _sendBusy = false; }
            });
            FramesSent++;

            if (Time.unscaledTime >= _nextLogTime)
            {
                _nextLogTime = Time.unscaledTime + 3.0f;
                float spd = car != null ? car.CurrentForwardSpeedMps : 0f;
                int lap = lapTracker != null ? lapTracker.LapCount : 0;
                int col = lapTracker != null ? lapTracker.CollisionCount : 0;
                Debug.Log($"[RCSimNurb] Live stats | speed={spd:F2} m/s | framesSent={FramesSent} | cmdsRecv={CommandsReceived} | lap={lap} | collisions={col} | blindMode={strictBlindMode}");
            }
        }

        private string BuildBridgePacket()
        {
            var inv = CultureInfo.InvariantCulture;

            string lidarB64 = "";
            if (lidar != null)
            {
                float[] ranges = lidar.Scan();
                lidarB64 = lidar.EncodeGzipBase64(ranges);
            }

            string camB64 = "";
            if (sendCamera && frontCamera != null)
            {
                camB64 = frontCamera.CaptureBase64Jpeg();
            }

            Vector3 localVel = Vector3.zero;
            float yawRateRos = 0f;
            float latAccel = 0f;
            if (car != null && car.Body != null)
            {
#if UNITY_6000_0_OR_NEWER
                Vector3 wVel = car.Body.linearVelocity;
#else
                Vector3 wVel = car.Body.velocity;
#endif
                localVel = car.transform.InverseTransformDirection(wVel);
                // Unity +Y angular vel is clockwise (right); ROS +Z yaw rate is CCW (left)
                yawRateRos = -car.Body.angularVelocity.y;
                float dt = Mathf.Max(0.01f, Time.unscaledDeltaTime);
                latAccel = Mathf.Clamp((-localVel.x - _prevLateralSpeed) / dt, -25f, 25f);
                _prevLateralSpeed = -localVel.x;
            }

            string posStr = "0 0 0";
            string quatStr = "0 0 0 1";
            if (!strictBlindMode && car != null)
            {
                Vector3 p = car.transform.position;
                Quaternion q = car.transform.rotation;
                posStr = string.Format(inv, "{0:F3} {1:F3} {2:F3}", p.z, -p.x, p.y);
                quatStr = string.Format(inv, "{0:F4} {1:F4} {2:F4} {3:F4}", q.x, q.y, q.z, q.w);
            }

            int lapCount = lapTracker != null ? lapTracker.LapCount : 0;
            float lapTime = lapTracker != null ? lapTracker.CurrentLapTime : 0f;
            int collisions = lapTracker != null ? lapTracker.CollisionCount : 0;
            float thr = car != null ? car.commandedThrottle : 0f;
            float str = car != null ? car.commandedSteering : 0f;

            var sb = new StringBuilder(lidarB64.Length + camB64.Length + 512);
            sb.Append("42[\"Bridge\",{");
            sb.Append("\"V1 LIDAR Range Array\":\"").Append(lidarB64).Append("\",");
            sb.Append("\"V1 Front Camera Image\":\"").Append(camB64).Append("\",");
            sb.AppendFormat(inv, "\"V1 Linear Velocity\":\"{0:F3} {1:F3} {2:F3}\",", localVel.z, -localVel.x, localVel.y);
            sb.AppendFormat(inv, "\"V1 Angular Velocity\":\"0.0000 0.0000 {0:F4}\",", yawRateRos);
            sb.AppendFormat(inv, "\"V1 Linear Acceleration\":\"0.000 {0:F3} 0.000\",", latAccel);
            sb.Append("\"V1 Position\":\"").Append(posStr).Append("\",");
            sb.Append("\"V1 Orientation Quaternion\":\"").Append(quatStr).Append("\",");
            sb.AppendFormat(inv, "\"V1 Throttle\":\"{0:F4}\",", thr);
            sb.AppendFormat(inv, "\"V1 Steering\":\"{0:F4}\",", str);
            sb.AppendFormat(inv, "\"V1 Lap Count\":\"{0}\",", lapCount);
            sb.AppendFormat(inv, "\"V1 Lap Time\":\"{0:F2}\",", lapTime);
            sb.AppendFormat(inv, "\"V1 Collisions\":\"{0}\"", collisions);
            sb.Append("}]");
            return sb.ToString();
        }

        private void ParseBridgeCommand(string jsonArray)
        {
            if (string.IsNullOrEmpty(jsonArray) || car == null) return;
            // Minimal zero-dependency parser for ["Bridge",{"V1 Throttle":"0.1234","V1 Steering":"-0.0500","V1 Reset":"False"}]
            if (TryExtractJsonString(jsonArray, "V1 Throttle", out string thrStr) &&
                TryExtractJsonString(jsonArray, "V1 Steering", out string steStr))
            {
                var inv = CultureInfo.InvariantCulture;
                if (float.TryParse(thrStr.Replace(',', '.'), NumberStyles.Float, inv, out float thr) &&
                    float.TryParse(steStr.Replace(',', '.'), NumberStyles.Float, inv, out float ste))
                {
                    car.ApplyCommand(thr, ste);
                    _lastCmdTime = Time.unscaledTime;
                    CommandsReceived++;
                }
            }
            if (TryExtractJsonString(jsonArray, "V1 Reset", out string rstStr) &&
                string.Equals(rstStr, "True", StringComparison.OrdinalIgnoreCase))
            {
                _pendingReset = true;
            }
        }

        private static bool TryExtractJsonString(string json, string key, out string value)
        {
            value = null;
            string token = "\"" + key + "\"";
            int kIdx = json.IndexOf(token, StringComparison.Ordinal);
            if (kIdx < 0) return false;
            int colon = json.IndexOf(':', kIdx + token.Length);
            if (colon < 0) return false;
            int q1 = json.IndexOf('"', colon + 1);
            if (q1 < 0) return false;
            int q2 = json.IndexOf('"', q1 + 1);
            if (q2 < 0) return false;
            value = json.Substring(q1 + 1, q2 - q1 - 1);
            return true;
        }

        private void OnDestroy()
        {
            try { _cts?.Cancel(); } catch { }
            try { _ws?.Dispose(); } catch { }
            _cts?.Dispose();
        }
    }
}
