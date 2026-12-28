using UnityEngine;

namespace RCSimNurb
{
    public class ChaseCameraFollow : MonoBehaviour
    {
        public Transform target;
        public Vector3 localOffset = new Vector3(0f, 1.35f, -2.5f);
        public float followLerp = 8f;
        public float lookHeight = 0.25f;

        private void LateUpdate()
        {
            if (target == null) return;
            Vector3 desired = target.TransformPoint(localOffset);
            transform.position = Vector3.Lerp(transform.position, desired, 1f - Mathf.Exp(-followLerp * Time.deltaTime));
            transform.LookAt(target.position + Vector3.up * lookHeight);
        }
    }
}
