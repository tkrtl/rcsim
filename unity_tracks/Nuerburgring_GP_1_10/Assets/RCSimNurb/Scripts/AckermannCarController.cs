using System;
using UnityEngine;

namespace RCSimNurb
{
    /// <summary>
    /// 1:10 scale Ackermann RC car physics controller for Unity 6.7 (6000.x).
    /// Steering convention matches ROS / AutoDRIVE exactly:
    ///   steeringNorm > 0  -> TURN LEFT  -> WheelCollider.steerAngle < 0
    ///   steeringNorm < 0  -> TURN RIGHT -> WheelCollider.steerAngle > 0
    /// </summary>
    [RequireComponent(typeof(Rigidbody))]
    public class AckermannCarController : MonoBehaviour
    {
        [Header("1:10 RC Dimensions & Mass")]
        public float wheelbaseM = 0.33f;
        public float trackWidthM = 0.31f;
        public float maxSteerDeg = 24.0f;
        public float servoRateDegPerSec = 240.0f;
        public float maxSpeedMps = 8.5f;
        public float maxMotorTorque = 1.2f;
        public float maxBrakeTorque = 3.5f;
        [Range(0.4f, 1.4f)]
        public float tireGripScale = 1.0f;

        [Header("Wheel Colliders")]
        public WheelCollider frontLeftCollider;
        public WheelCollider frontRightCollider;
        public WheelCollider rearLeftCollider;
        public WheelCollider rearRightCollider;

        [Header("Visual Wheel Meshes (Optional)")]
        public Transform frontLeftMesh;
        public Transform frontRightMesh;
        public Transform rearLeftMesh;
        public Transform rearRightMesh;

        [Header("Runtime Command State")]
        [Range(-1f, 1f)] public float commandedThrottle;
        [Range(-1f, 1f)] public float commandedSteering;
        public bool externalControlActive;

        private Rigidbody _rb;
        private Vector3 _spawnPos;
        private Quaternion _spawnRot;
        private float _appliedGripScale = -1f;
        private float _currentSteerDeg;

        public Rigidbody Body => _rb;
        public float CurrentForwardSpeedMps
        {
            get
            {
                if (_rb == null) return 0f;
#if UNITY_6000_0_OR_NEWER
                return Vector3.Dot(_rb.linearVelocity, transform.forward);
#else
                return Vector3.Dot(_rb.velocity, transform.forward);
#endif
            }
        }

        private void Awake()
        {
            _rb = GetComponent<Rigidbody>();
            _rb.mass = 3.5f;
            _rb.centerOfMass = new Vector3(0f, -0.05f, 0.02f);
#if UNITY_6000_0_OR_NEWER
            _rb.linearDamping = 0.08f;
            _rb.angularDamping = 0.35f;
#else
            _rb.drag = 0.08f;
            _rb.angularDrag = 0.35f;
#endif
            _spawnPos = transform.position;
            _spawnRot = transform.rotation;
            if (frontLeftCollider != null)
            {
                frontLeftCollider.ConfigureVehicleSubsteps(5f, 12, 15);
            }
            ApplyTireGrip();
        }

        public void SetSpawnPose(Vector3 pos, Quaternion rot)
        {
            _spawnPos = pos;
            _spawnRot = rot;
        }

        public void ApplyCommand(float throttleNorm, float steeringNorm)
        {
            commandedThrottle = Mathf.Clamp(throttleNorm, -1f, 1f);
            commandedSteering = Mathf.Clamp(steeringNorm, -1f, 1f);
            externalControlActive = true;
        }

        public void ResetPose()
        {
            commandedThrottle = 0f;
            commandedSteering = 0f;
            _currentSteerDeg = 0f;
            transform.SetPositionAndRotation(_spawnPos, _spawnRot);
            if (_rb != null)
            {
#if UNITY_6000_0_OR_NEWER
                _rb.linearVelocity = Vector3.zero;
#else
                _rb.velocity = Vector3.zero;
#endif
                _rb.angularVelocity = Vector3.zero;
            }
        }

        private void ApplyTireGrip()
        {
            _appliedGripScale = tireGripScale;
            WheelCollider[] wheels = { frontLeftCollider, frontRightCollider, rearLeftCollider, rearRightCollider };
            foreach (var w in wheels)
            {
                if (w == null) continue;
                w.mass = 0.08f;
                w.wheelDampingRate = 0.0005f;
                var fwd = w.forwardFriction;
                fwd.stiffness = 1.8f * tireGripScale;
                w.forwardFriction = fwd;
                var side = w.sidewaysFriction;
                side.stiffness = 2.2f * tireGripScale;
                w.sidewaysFriction = side;
            }
        }

        private void FixedUpdate()
        {
            if (Mathf.Abs(_appliedGripScale - tireGripScale) > 1e-3f)
            {
                ApplyTireGrip();
            }

            float throttle = commandedThrottle;
            float steer = commandedSteering;

            // Optional manual driving when external bridge is disconnected
#if ENABLE_LEGACY_INPUT_MANAGER
            if (!externalControlActive)
            {
                throttle = Input.GetAxis("Vertical");
                // Left arrow / A -> positive ROS steering
                steer = -Input.GetAxis("Horizontal");
            }
            if (Input.GetKeyDown(KeyCode.R))
            {
                ResetPose();
                return;
            }
#endif

            if (frontLeftCollider == null || frontRightCollider == null || rearLeftCollider == null || rearRightCollider == null)
                return;

            // ROS/AutoDRIVE +1.0 = LEFT -> Unity WheelCollider negative steerAngle
            // Realistic RC servo ramp + true Ackermann inner/outer wheel geometry
            float targetSteerDeg = -Mathf.Clamp(steer, -1f, 1f) * maxSteerDeg;
            _currentSteerDeg = Mathf.MoveTowards(_currentSteerDeg, targetSteerDeg, servoRateDegPerSec * Time.fixedDeltaTime);
            if (Mathf.Abs(_currentSteerDeg) < 0.1f)
            {
                frontLeftCollider.steerAngle = _currentSteerDeg;
                frontRightCollider.steerAngle = _currentSteerDeg;
            }
            else
            {
                float absRad = Mathf.Abs(_currentSteerDeg) * Mathf.Deg2Rad;
                float turnR = wheelbaseM / Mathf.Tan(absRad);
                float halfTrack = 0.5f * trackWidthM;
                float innerDeg = Mathf.Atan(wheelbaseM / Mathf.Max(0.15f, turnR - halfTrack)) * Mathf.Rad2Deg;
                float outerDeg = Mathf.Atan(wheelbaseM / (turnR + halfTrack)) * Mathf.Rad2Deg;
                if (_currentSteerDeg > 0f)
                {
                    // Turning RIGHT (+steerAngle)
                    frontLeftCollider.steerAngle = outerDeg;
                    frontRightCollider.steerAngle = innerDeg;
                }
                else
                {
                    // Turning LEFT (-steerAngle)
                    frontLeftCollider.steerAngle = -innerDeg;
                    frontRightCollider.steerAngle = -outerDeg;
                }
            }

            float speed = CurrentForwardSpeedMps;
            float motor = 0f;
            float brake = 0f;

            if (throttle > 0.01f)
            {
                if (speed < maxSpeedMps)
                {
                    float speedFade = Mathf.Clamp01((maxSpeedMps - speed) / 1.5f);
                    motor = throttle * maxMotorTorque * (0.35f + 0.65f * speedFade);
                }
                else
                {
                    brake = 0.25f * maxBrakeTorque;
                }
            }
            else if (throttle < -0.01f)
            {
                if (speed > 0.35f)
                {
                    brake = Mathf.Abs(throttle) * maxBrakeTorque;
                }
                else
                {
                    motor = throttle * maxMotorTorque * 0.65f;
                }
            }
            else
            {
                brake = 0.15f * maxBrakeTorque;
            }

            // AWD torque split for crisp 1:10 RC traction
            float perWheelMotor = motor * 0.5f;
            frontLeftCollider.motorTorque = perWheelMotor * 0.6f;
            frontRightCollider.motorTorque = perWheelMotor * 0.6f;
            rearLeftCollider.motorTorque = perWheelMotor;
            rearRightCollider.motorTorque = perWheelMotor;

            frontLeftCollider.brakeTorque = brake;
            frontRightCollider.brakeTorque = brake;
            rearLeftCollider.brakeTorque = brake;
            rearRightCollider.brakeTorque = brake;

            SyncWheelVisual(frontLeftCollider, frontLeftMesh);
            SyncWheelVisual(frontRightCollider, frontRightMesh);
            SyncWheelVisual(rearLeftCollider, rearLeftMesh);
            SyncWheelVisual(rearRightCollider, rearRightMesh);
        }

        private static void SyncWheelVisual(WheelCollider wc, Transform mesh)
        {
            if (wc == null || mesh == null) return;
            wc.GetWorldPose(out Vector3 pos, out Quaternion rot);
            mesh.SetPositionAndRotation(pos, rot);
        }
    }
}
