using System;
using UnityEngine;

namespace RCSimNurb
{
    /// <summary>
    /// Reuses a single RenderTexture + Texture2D to capture compressed JPEG Base64 frames
    /// for AutoDRIVE's 'V1 Front Camera Image' telemetry field.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public class FrontCameraSensor : MonoBehaviour
    {
        public int width = 320;
        public int height = 240;
        [Range(30, 95)] public int jpegQuality = 70;

        private Camera _cam;
        private RenderTexture _rt;
        private Texture2D _tex;

        private void Awake()
        {
            _cam = GetComponent<Camera>();
            _cam.enabled = false; // render explicitly on demand
            EnsureBuffers();
        }

        private void EnsureBuffers()
        {
            int w = Mathf.Clamp(width, 64, 1280);
            int h = Mathf.Clamp(height, 48, 960);
            if (_rt == null || _rt.width != w || _rt.height != h)
            {
                if (_rt != null) _rt.Release();
                _rt = new RenderTexture(w, h, 16, RenderTextureFormat.ARGB32);
                _rt.Create();
            }
            if (_tex == null || _tex.width != w || _tex.height != h)
            {
                if (_tex != null) Destroy(_tex);
                _tex = new Texture2D(w, h, TextureFormat.RGB24, false);
            }
        }

        public string CaptureBase64Jpeg()
        {
            if (_cam == null) _cam = GetComponent<Camera>();
            EnsureBuffers();

            RenderTexture prevActive = RenderTexture.active;
            RenderTexture prevTarget = _cam.targetTexture;
            try
            {
                _cam.targetTexture = _rt;
                _cam.Render();
                RenderTexture.active = _rt;
                _tex.ReadPixels(new Rect(0, 0, _rt.width, _rt.height), 0, 0, false);
                _tex.Apply(false, false);
                byte[] jpg = _tex.EncodeToJPG(jpegQuality);
                return Convert.ToBase64String(jpg);
            }
            finally
            {
                _cam.targetTexture = prevTarget;
                RenderTexture.active = prevActive;
            }
        }

        private void OnDestroy()
        {
            if (_rt != null)
            {
                _rt.Release();
                Destroy(_rt);
                _rt = null;
            }
            if (_tex != null)
            {
                Destroy(_tex);
                _tex = null;
            }
        }
    }
}
