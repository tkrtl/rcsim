#if UNITY_EDITOR
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace RCSimNurb.Editor
{
    public enum BarrierMode
    {
        OpenTrackRealistic = 0,
        TracksideArmco = 1,
        WideRunoff = 2,
    }

    /// <summary>
    /// One-click Unity 6.7 EditorWindow that builds a realistic 1:10 Nürburgring GP-Strecke
    /// (white-lined asphalt, red/white kerbs, gravel traps, Eifel pine forest, sponsor billboards,
    /// brake-marker boards, tire stacks, grandstand, pit wall, floodlight poles, traffic cones,
    /// start/finish gantry, chase camera, and blind 1:10 RC car). Zero external assets required.
    /// </summary>
    public class NurbTrackBuilderWindow : EditorWindow
    {
        private BarrierMode _barrierMode = BarrierMode.OpenTrackRealistic;
        private bool _enable3DElevation = false;
        private float _barrierHeightM = 0.45f;
        private float _wideRunoffExtraM = 1.10f;
        private float _tireGripScale = 1.0f;
        private bool _strictBlindMode = true;
        private bool _sendCamera = true;
        private string _resourceName = "nuerburgring_gp_1_10";

        private const string GeneratedAssetsDir = "Assets/RCSimNurb/Generated";
        private const string ScenePath = "Assets/Scenes/Nurburgring_GP_1_10.unity";
        private const string BuildExePath = "Builds/NurbBlindSim.exe";

        [MenuItem("RC Sim/Build Nurburgring GP 1:10")]
        public static void ShowWindow()
        {
            var win = GetWindow<NurbTrackBuilderWindow>("Nürburgring GP 1:10");
            win.minSize = new Vector2(380, 320);
        }

        public static void BuildAndSaveSceneBatch()
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var win = CreateInstance<NurbTrackBuilderWindow>();
            try
            {
                win._barrierMode = BarrierMode.OpenTrackRealistic;
                win._enable3DElevation = false;
                win._barrierHeightM = 0.45f;
                win._tireGripScale = 1.0f;
                win._strictBlindMode = true;
                win._sendCamera = true;
                win.BuildScene();
            }
            finally
            {
                DestroyImmediate(win);
            }

            if (!AssetDatabase.IsValidFolder("Assets/Scenes"))
            {
                AssetDatabase.CreateFolder("Assets", "Scenes");
            }
            EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(), ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            Debug.Log($"[RCSimNurb] Saved scene to {ScenePath}");
        }

        public static void BuildWindowsPlayerBatch()
        {
            BuildAndSaveSceneBatch();

            PlayerSettings.runInBackground = true;
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 720;

            string buildDir = Path.GetDirectoryName(BuildExePath);
            if (!string.IsNullOrEmpty(buildDir) && !Directory.Exists(buildDir))
            {
                Directory.CreateDirectory(buildDir);
            }

            var options = new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = BuildExePath,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None,
            };

            BuildReport report = BuildPipeline.BuildPlayer(options);
            BuildSummary summary = report.summary;
            Debug.Log($"[RCSimNurb] Build result: {summary.result} | size={summary.totalSize} bytes | errors={summary.totalErrors} | time={summary.totalTime}");
            if (summary.result != BuildResult.Succeeded)
            {
                EditorApplication.Exit(1);
            }
        }

        private void OnGUI()
        {
            EditorGUILayout.LabelField("Nürburgring GP-Strecke (1:10) Builder", EditorStyles.boldLabel);
            EditorGUILayout.HelpBox(
                "OpenTrackRealistic removes trackside barriers and populates Eifel trees, sponsor billboards, gravel traps, brake markers, tire stacks, grandstand, pit wall, and cones.",
                MessageType.Info);

            _resourceName = EditorGUILayout.TextField("Telemetry Resource", _resourceName);
            _barrierMode = (BarrierMode)EditorGUILayout.EnumPopup("Barrier Mode", _barrierMode);
            if (_barrierMode == BarrierMode.WideRunoff)
            {
                _wideRunoffExtraM = EditorGUILayout.Slider("Extra Runoff (m)", _wideRunoffExtraM, 0.4f, 3.0f);
            }
            _enable3DElevation = EditorGUILayout.Toggle("Enable 3D Elevation", _enable3DElevation);
            if (_barrierMode != BarrierMode.OpenTrackRealistic)
            {
                _barrierHeightM = EditorGUILayout.Slider("Barrier Height (m)", _barrierHeightM, 0.25f, 0.90f);
            }
            _tireGripScale = EditorGUILayout.Slider("Tire Grip Mu Scale", _tireGripScale, 0.50f, 1.25f);
            _strictBlindMode = EditorGUILayout.Toggle("Strict Blind Mode (0 GT)", _strictBlindMode);
            _sendCamera = EditorGUILayout.Toggle("Stream Front Camera", _sendCamera);

            EditorGUILayout.Space(10);
            if (GUILayout.Button("Build Track & 1:10 RC Car in Scene", GUILayout.Height(36)))
            {
                BuildScene();
            }
        }

        private static void ResetGeneratedAssetsFolder()
        {
            if (AssetDatabase.IsValidFolder(GeneratedAssetsDir))
            {
                AssetDatabase.DeleteAsset(GeneratedAssetsDir);
            }
            if (!AssetDatabase.IsValidFolder("Assets/RCSimNurb"))
            {
                AssetDatabase.CreateFolder("Assets", "RCSimNurb");
            }
            AssetDatabase.CreateFolder("Assets/RCSimNurb", "Generated");
        }

        private static string SanitizeAssetName(string raw)
        {
            foreach (char c in Path.GetInvalidFileNameChars())
            {
                raw = raw.Replace(c, '_');
            }
            return raw.Replace(' ', '_');
        }

        private static Texture2D SaveTextureAsset(Texture2D tex, string name)
        {
            tex.name = name;
            tex.Apply(true, false);
            string assetPath = $"{GeneratedAssetsDir}/{SanitizeAssetName(name)}.asset";
            AssetDatabase.CreateAsset(tex, assetPath);
            return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath) ?? tex;
        }

        private static Material MakeMaterial(string name, Color color, float smoothness = 0.2f, Texture2D mainTex = null, Vector2? tiling = null, Color? emission = null)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Lit")
                            ?? Shader.Find("Standard")
                            ?? Shader.Find("Diffuse");
            var mat = new Material(shader) { name = name };
            if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", color);
            if (mat.HasProperty("_Color")) mat.SetColor("_Color", color);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", smoothness);
            if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness", smoothness);
            if (mainTex != null)
            {
                if (mat.HasProperty("_BaseMap")) mat.SetTexture("_BaseMap", mainTex);
                if (mat.HasProperty("_MainTex")) mat.SetTexture("_MainTex", mainTex);
                if (tiling.HasValue)
                {
                    if (mat.HasProperty("_BaseMap")) mat.SetTextureScale("_BaseMap", tiling.Value);
                    if (mat.HasProperty("_MainTex")) mat.SetTextureScale("_MainTex", tiling.Value);
                }
            }
            if (emission.HasValue && mat.HasProperty("_EmissionColor"))
            {
                mat.EnableKeyword("_EMISSION");
                mat.SetColor("_EmissionColor", emission.Value);
            }
            string assetPath = $"{GeneratedAssetsDir}/{SanitizeAssetName(name)}.mat";
            AssetDatabase.CreateAsset(mat, assetPath);
            return AssetDatabase.LoadAssetAtPath<Material>(assetPath) ?? mat;
        }

        private static Mesh SaveMeshAsset(Mesh mesh)
        {
            string assetPath = $"{GeneratedAssetsDir}/{SanitizeAssetName(mesh.name)}.asset";
            AssetDatabase.CreateAsset(mesh, assetPath);
            return AssetDatabase.LoadAssetAtPath<Mesh>(assetPath) ?? mesh;
        }

        private static Texture2D CreateAsphaltWhiteLinesTexture()
        {
            int w = 512, h = 512;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat };
            var rng = new System.Random(101);
            var cols = new Color32[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float u = x / (float)(w - 1);
                    // Crisp white track-limit lines on both edges (BEV tracker locks cleanly onto these!)
                    bool isEdgeLine = (u >= 0.025f && u <= 0.068f) || (u >= 0.932f && u <= 0.975f);
                    if (isEdgeLine)
                    {
                        byte wg = (byte)Mathf.Clamp(236 + rng.Next(-10, 12), 215, 252);
                        cols[y * w + x] = new Color32(wg, wg, wg, 255);
                        continue;
                    }
                    // Dark speckled motorsport asphalt + subtle worn racing groove
                    float centerDist = Mathf.Abs(u - 0.5f);
                    float groove = Mathf.Exp(-centerDist * centerDist * 20f) * 8f;
                    int baseV = 48 - Mathf.RoundToInt(groove) + rng.Next(-8, 9);
                    byte r = (byte)Mathf.Clamp(baseV, 28, 72);
                    byte g = (byte)Mathf.Clamp(baseV + 1, 29, 74);
                    byte b = (byte)Mathf.Clamp(baseV + 3, 31, 78);
                    cols[y * w + x] = new Color32(r, g, b, 255);
                }
            }
            tex.SetPixels32(cols);
            return SaveTextureAsset(tex, "Tex_Asphalt_WhiteLines");
        }

        private static Texture2D CreateSpeckleTexture(string name, Color baseCol, int variance, int seed)
        {
            int w = 256, h = 256;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat };
            var rng = new System.Random(seed);
            var cols = new Color32[w * h];
            byte br = (byte)Mathf.Clamp(Mathf.RoundToInt(baseCol.r * 255f), 0, 255);
            byte bg = (byte)Mathf.Clamp(Mathf.RoundToInt(baseCol.g * 255f), 0, 255);
            byte bb = (byte)Mathf.Clamp(Mathf.RoundToInt(baseCol.b * 255f), 0, 255);
            for (int i = 0; i < cols.Length; i++)
            {
                int d = rng.Next(-variance, variance + 1);
                cols[i] = new Color32(
                    (byte)Mathf.Clamp(br + d, 0, 255),
                    (byte)Mathf.Clamp(bg + d + rng.Next(-4, 5), 0, 255),
                    (byte)Mathf.Clamp(bb + d, 0, 255),
                    255);
            }
            tex.SetPixels32(cols);
            return SaveTextureAsset(tex, name);
        }

        private static Texture2D CreateSponsorBillboardTexture(string name, Color bg, Color accent, Color stripe)
        {
            int w = 256, h = 128;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Clamp };
            var cols = new Color32[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    bool border = x < 6 || x >= w - 6 || y < 6 || y >= h - 6;
                    float diag = (x + y * 0.85f) % 64f;
                    bool chevron = x > w * 0.68f && diag < 22f;
                    bool midBand = y >= 48 && y <= 80 && x >= 22 && x <= 165;
                    bool subBar = y >= 24 && y <= 34 && x >= 22 && x <= 125;
                    Color c = border ? Color.white : (chevron ? accent : bg);
                    if (!border && midBand) c = stripe;
                    else if (!border && subBar) c = accent;
                    cols[y * w + x] = c;
                }
            }
            tex.SetPixels32(cols);
            return SaveTextureAsset(tex, name);
        }

        private static Texture2D CreateBrakeMarkerTexture()
        {
            int w = 128, h = 128;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Clamp };
            var cols = new Color32[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    bool border = x < 8 || x >= w - 8 || y < 8 || y >= h - 8;
                    bool redStripe = ((y / 20) % 2 == 0);
                    Color c = border ? Color.white : (redStripe ? new Color(0.84f, 0.10f, 0.10f) : new Color(0.96f, 0.96f, 0.98f));
                    cols[y * w + x] = c;
                }
            }
            tex.SetPixels32(cols);
            return SaveTextureAsset(tex, "Tex_BrakeMarker");
        }

        private static Texture2D CreateCheckeredTexture()
        {
            int w = 256, h = 64;
            var tex = new Texture2D(w, h, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat };
            var cols = new Color32[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    bool white = (((x / 16) + (y / 16)) % 2) == 0;
                    cols[y * w + x] = white ? new Color32(244, 244, 246, 255) : new Color32(24, 26, 30, 255);
                }
            }
            tex.SetPixels32(cols);
            return SaveTextureAsset(tex, "Tex_Checkered_SF");
        }

        private static Mesh BuildConeMesh(string name, float radius, float height, int segments = 10)
        {
            var verts = new Vector3[segments + 2];
            var tris = new List<int>(segments * 6);
            verts[0] = new Vector3(0f, height, 0f); // apex
            verts[1] = Vector3.zero; // base center
            for (int i = 0; i < segments; i++)
            {
                float a = (2f * Mathf.PI * i) / segments;
                verts[i + 2] = new Vector3(Mathf.Cos(a) * radius, 0f, Mathf.Sin(a) * radius);
            }
            for (int i = 0; i < segments; i++)
            {
                int curr = i + 2;
                int next = ((i + 1) % segments) + 2;
                // Side face (clockwise from outside)
                tris.Add(0); tris.Add(next); tris.Add(curr);
                // Bottom cap
                tris.Add(1); tris.Add(curr); tris.Add(next);
            }
            var mesh = new Mesh { name = name };
            mesh.vertices = verts;
            mesh.triangles = tris.ToArray();
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return SaveMeshAsset(mesh);
        }

        private static bool IsClearOfTrack(Vector3 pt, TrackWaypoint[] wps, float extraMargin)
        {
            for (int i = 0; i < wps.Length; i += 2)
            {
                var w = wps[i];
                float dx = pt.x - w.x_m;
                float dz = pt.z - w.z_m;
                float minDist = 0.5f * w.total_width_m + extraMargin;
                if (dx * dx + dz * dz < minDist * minDist)
                    return false;
            }
            return true;
        }

        private void BuildScene()
        {
            TextAsset jsonAsset = Resources.Load<TextAsset>(_resourceName);
            if (jsonAsset == null)
            {
                EditorUtility.DisplayDialog(
                    "Telemetry JSON Not Found",
                    $"Could not load Resources/{_resourceName}.json. Ensure Assets/RCSimNurb/Resources/{_resourceName}.json exists.",
                    "OK");
                return;
            }

            TrackTelemetryRoot data = JsonUtility.FromJson<TrackTelemetryRoot>(jsonAsset.text);
            if (data == null || data.waypoints == null || data.waypoints.Length < 20)
            {
                EditorUtility.DisplayDialog("Invalid Telemetry", "Track JSON contains fewer than 20 waypoints.", "OK");
                return;
            }

            GameObject oldRoot = GameObject.Find("RCSim_Nurburgring_GP_1_10");
            if (oldRoot != null) Undo.DestroyObjectImmediate(oldRoot);

            ResetGeneratedAssetsFolder();

            var root = new GameObject("RCSim_Nurburgring_GP_1_10");
            Undo.RegisterCreatedObjectUndo(root, "Build Nurburgring GP 1:10");

            // Procedural textures & materials (URP + Built-in compatible)
            Texture2D texAsphalt = CreateAsphaltWhiteLinesTexture();
            Texture2D texGrass = CreateSpeckleTexture("Tex_Grass_Eifel", new Color(0.20f, 0.34f, 0.16f), 20, 202);
            Texture2D texGravel = CreateSpeckleTexture("Tex_Gravel_Trap", new Color(0.62f, 0.56f, 0.45f), 28, 303);
            Texture2D texBrake = CreateBrakeMarkerTexture();
            Texture2D texChecker = CreateCheckeredTexture();

            Material matAsphalt = MakeMaterial("Mat_Asphalt_WhiteLines", Color.white, 0.18f, texAsphalt);
            Material matGrass = MakeMaterial("Mat_Grass_Eifel", Color.white, 0.05f, texGrass, new Vector2(45f, 45f));
            Material matGravel = MakeMaterial("Mat_Gravel_Trap", Color.white, 0.04f, texGravel);
            Material matKerbRed = MakeMaterial("Mat_KerbRed", new Color(0.82f, 0.11f, 0.11f), 0.25f);
            Material matKerbWhite = MakeMaterial("Mat_KerbWhite", new Color(0.93f, 0.94f, 0.96f), 0.25f);
            Material matBarrier = MakeMaterial("Mat_ArmcoBarrier", new Color(0.76f, 0.79f, 0.84f), 0.45f);
            Material matGantry = MakeMaterial("Mat_Gantry", new Color(0.11f, 0.13f, 0.17f), 0.35f);
            Material matSteel = MakeMaterial("Mat_Steel_Dark", new Color(0.22f, 0.24f, 0.28f), 0.55f);
            Material matStartLine = MakeMaterial("Mat_StartLine_Checker", Color.white, 0.15f, texChecker);
            Material matCarBody = MakeMaterial("Mat_CarBody", new Color(0.0f, 0.72f, 0.92f), 0.65f);
            Material matTire = MakeMaterial("Mat_Tire", new Color(0.08f, 0.08f, 0.09f), 0.10f);
            Material matTrunk = MakeMaterial("Mat_Tree_Trunk", new Color(0.32f, 0.20f, 0.12f), 0.08f);
            Material matPineDark = MakeMaterial("Mat_Pine_Dark", new Color(0.09f, 0.24f, 0.11f), 0.06f);
            Material matPineMid = MakeMaterial("Mat_Pine_Mid", new Color(0.13f, 0.31f, 0.13f), 0.06f);
            Material matBrake = MakeMaterial("Mat_BrakeMarker", Color.white, 0.22f, texBrake);
            Material matCone = MakeMaterial("Mat_TrafficCone", new Color(0.96f, 0.34f, 0.04f), 0.35f);
            Material matStandDeck = MakeMaterial("Mat_Grandstand_Deck", new Color(0.55f, 0.57f, 0.60f), 0.20f);
            Material matStandRoof = MakeMaterial("Mat_Grandstand_Roof", new Color(0.86f, 0.88f, 0.91f), 0.35f);
            Material matStandAccent = MakeMaterial("Mat_Grandstand_Accent", new Color(0.78f, 0.12f, 0.14f), 0.35f);
            Material matRedLight = MakeMaterial("Mat_StartLight_Red", new Color(0.95f, 0.12f, 0.10f), 0.4f, null, null, new Color(0.9f, 0.1f, 0.08f));
            Material matLamp = MakeMaterial("Mat_Floodlight_Lamp", new Color(1.0f, 0.96f, 0.84f), 0.5f, null, null, new Color(0.9f, 0.85f, 0.65f));

            Material[] billboardMats =
            {
                MakeMaterial("Mat_BB_NurbRed", Color.white, 0.25f, CreateSponsorBillboardTexture("Tex_BB_NurbRed", new Color(0.76f, 0.10f, 0.12f), new Color(0.98f, 0.98f, 0.98f), new Color(0.12f, 0.12f, 0.15f))),
                MakeMaterial("Mat_BB_RoboCyan", Color.white, 0.25f, CreateSponsorBillboardTexture("Tex_BB_RoboCyan", new Color(0.06f, 0.14f, 0.24f), new Color(0.0f, 0.84f, 1.0f), new Color(0.95f, 0.97f, 1.0f))),
                MakeMaterial("Mat_BB_EifelGreen", Color.white, 0.25f, CreateSponsorBillboardTexture("Tex_BB_EifelGreen", new Color(0.08f, 0.32f, 0.16f), new Color(0.95f, 0.78f, 0.12f), new Color(0.95f, 0.97f, 0.92f))),
                MakeMaterial("Mat_BB_RaceYellow", Color.white, 0.25f, CreateSponsorBillboardTexture("Tex_BB_RaceYellow", new Color(0.94f, 0.72f, 0.06f), new Color(0.10f, 0.10f, 0.12f), new Color(0.12f, 0.12f, 0.15f))),
                MakeMaterial("Mat_BB_TeleBlue", Color.white, 0.25f, CreateSponsorBillboardTexture("Tex_BB_TeleBlue", new Color(0.08f, 0.28f, 0.68f), new Color(0.98f, 0.42f, 0.08f), new Color(0.95f, 0.97f, 1.0f))),
            };

            Mesh pineConeMesh = BuildConeMesh("Mesh_Pine_Tier", 0.5f, 1.0f, 10);
            Mesh trafficConeMesh = BuildConeMesh("Mesh_Traffic_Cone", 0.09f, 0.26f, 10);

            var wps = data.waypoints;
            int n = wps.Length;

            // Eifel Grass Ground Terrain
            var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.name = "Ground_Terrain_Eifel";
            ground.transform.SetParent(root.transform);
            ground.transform.position = new Vector3(0f, -0.04f, 20f);
            ground.transform.localScale = new Vector3(60f, 1f, 60f);
            ground.GetComponent<Renderer>().sharedMaterial = matGrass;

            // Textured Asphalt Ribbon with bright white track-limit lines
            BuildRibbonObject("Track_Asphalt", root.transform, wps, 0f, 0f, 0f, _enable3DElevation, matAsphalt, addCollider: true);

            // Alternating Red/White Kerb stripes
            BuildKerbs(root.transform, wps, _enable3DElevation, matKerbRed, matKerbWhite);

            // Gravel traps along outer edge of sharp corners
            BuildGravelTraps(root.transform, wps, _enable3DElevation, matGravel);

            // Optional Barriers (DISABLED in OpenTrackRealistic!)
            if (_barrierMode == BarrierMode.TracksideArmco || _barrierMode == BarrierMode.WideRunoff)
            {
                float extraBarrier = _barrierMode == BarrierMode.WideRunoff ? _wideRunoffExtraM : 0.0f;
                if (extraBarrier > 0.05f)
                {
                    BuildShoulderRibbon("Runoff_Left", root.transform, wps, true, 0f, extraBarrier, -0.015f, _enable3DElevation, matGrass);
                    BuildShoulderRibbon("Runoff_Right", root.transform, wps, false, 0f, extraBarrier, -0.015f, _enable3DElevation, matGrass);
                }
                BuildBarrierWall("Barrier_Left_Wall", root.transform, wps, true, extraBarrier + 0.16f, _barrierHeightM, _enable3DElevation, matBarrier);
                BuildBarrierWall("Barrier_Right_Wall", root.transform, wps, false, extraBarrier + 0.16f, _barrierHeightM, _enable3DElevation, matBarrier);
            }

            // Start/Finish complex (checkered line, gantry w/ start lights, grandstand, pit wall, floodlights)
            BuildStartGantry(root.transform, wps[0], _enable3DElevation, matGantry, matStartLine, matRedLight);
            BuildStartFinishComplex(root.transform, wps, _enable3DElevation, matStandDeck, matStandRoof, matStandAccent, matSteel, matLamp, billboardMats[1]);

            // Rich external scenery: billboards, brake markers, tire stacks, cones, Eifel pine forest
            var propsRoot = new GameObject("Track_External_Objects");
            propsRoot.transform.SetParent(root.transform);
            BuildSponsorBillboards(propsRoot.transform, wps, _enable3DElevation, billboardMats, matSteel);
            BuildCornerBrakeMarkersAndTireStacks(propsRoot.transform, wps, _enable3DElevation, matBrake, matSteel, matKerbRed, matKerbWhite);
            BuildRoadsideCones(propsRoot.transform, wps, _enable3DElevation, trafficConeMesh, matCone);
            BuildEifelPineForest(propsRoot.transform, wps, _enable3DElevation, pineConeMesh, matTrunk, matPineDark, matPineMid);

            // Daylight Eifel atmosphere & soft sun shadows
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = new Color(0.72f, 0.79f, 0.86f);
            RenderSettings.fogStartDistance = 45f;
            RenderSettings.fogEndDistance = 175f;

#if UNITY_6000_0_OR_NEWER
            Light existingSun = FindFirstObjectByType<Light>();
#else
            Light existingSun = FindObjectOfType<Light>();
#endif
            if (existingSun == null)
            {
                var sunGo = new GameObject("Sun_DirectionalLight");
                sunGo.transform.SetParent(root.transform);
                existingSun = sunGo.AddComponent<Light>();
                existingSun.type = LightType.Directional;
            }
            existingSun.intensity = 1.30f;
            existingSun.color = new Color(1.0f, 0.96f, 0.90f);
            existingSun.shadows = LightShadows.Soft;
            existingSun.transform.rotation = Quaternion.Euler(42f, -38f, 0f);

            // Spawn 1:10 Ackermann RC Car at Start/Finish (facing +Z)
            float spawnY = (_enable3DElevation ? wps[0].y_elev_m : 0f) + 0.12f;
            var carGo = CreateAckermannCar(root.transform, new Vector3(0f, spawnY, -0.35f), Quaternion.identity, matCarBody, matTire);

            var bridge = carGo.GetComponent<AutoDriveSensorBridge>();
            bridge.strictBlindMode = _strictBlindMode;
            bridge.sendCamera = _sendCamera;

            var ctrl = carGo.GetComponent<AckermannCarController>();
            ctrl.tireGripScale = _tireGripScale;

            Camera mainCam = Camera.main;
            if (mainCam == null)
            {
                var camGo = new GameObject("Main Camera");
                camGo.tag = "MainCamera";
                mainCam = camGo.AddComponent<Camera>();
                camGo.AddComponent<AudioListener>();
            }
            mainCam.nearClipPlane = 0.05f;
            mainCam.farClipPlane = 500f;
            var follow = mainCam.GetComponent<ChaseCameraFollow>() ?? mainCam.gameObject.AddComponent<ChaseCameraFollow>();
            follow.target = carGo.transform;
            mainCam.transform.position = carGo.transform.position + new Vector3(0f, 1.35f, -2.5f);
            mainCam.transform.LookAt(carGo.transform.position + Vector3.up * 0.25f);

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Selection.activeGameObject = carGo;
            Debug.Log($"[RCSimNurb] Built '{data.trackName}' ({data.totalLengthM:F1} m, {n} pts, mode={_barrierMode}, elev3D={_enable3DElevation}, blind={_strictBlindMode}).");
        }

        private static void EdgePts(TrackWaypoint w, bool useElev, out Vector3 left, out Vector3 right)
        {
            float y = useElev ? w.y_elev_m : 0f;
            left = new Vector3(w.left_x, y, w.left_z);
            right = new Vector3(w.right_x, y, w.right_z);
        }

        private static void BuildRibbonObject(
            string name,
            Transform parent,
            TrackWaypoint[] wps,
            float leftExtra,
            float rightExtra,
            float yOff,
            bool useElev,
            Material mat,
            bool addCollider)
        {
            int n = wps.Length;
            var verts = new Vector3[n * 2];
            var uvs = new Vector2[n * 2];
            var tris = new int[n * 6];

            for (int i = 0; i < n; i++)
            {
                EdgePts(wps[i], useElev, out Vector3 l, out Vector3 r);
                Vector3 dir = (r - l).normalized;
                l -= dir * leftExtra;
                r += dir * rightExtra;
                l.y += yOff;
                r.y += yOff;
                verts[i * 2] = l;
                verts[i * 2 + 1] = r;
                float v = wps[i].s_m * 0.25f;
                uvs[i * 2] = new Vector2(0f, v);
                uvs[i * 2 + 1] = new Vector2(1f, v);

                int next = (i + 1) % n;
                int t = i * 6;
                tris[t] = i * 2;
                tris[t + 1] = next * 2;
                tris[t + 2] = i * 2 + 1;
                tris[t + 3] = i * 2 + 1;
                tris[t + 4] = next * 2;
                tris[t + 5] = next * 2 + 1;
            }

            var mesh = new Mesh { name = name + "_Mesh", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.vertices = verts;
            mesh.uv = uvs;
            mesh.triangles = tris;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            mesh = SaveMeshAsset(mesh);

            var go = new GameObject(name);
            go.transform.SetParent(parent);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = mat;
            if (addCollider) go.AddComponent<MeshCollider>().sharedMesh = mesh;
        }

        private static void BuildGravelTraps(Transform parent, TrackWaypoint[] wps, bool useElev, Material matGravel)
        {
            int n = wps.Length;
            var verts = new List<Vector3>();
            var uvs = new List<Vector2>();
            var tris = new List<int>();
            float gravelW = 2.6f;

            for (int i = 0; i < n; i++)
            {
                float k = wps[i].curvature_1pm;
                if (Mathf.Abs(k) < 0.16f) continue;
                int next = (i + 1) % n;
                bool outerIsLeft = k > 0f; // right turn -> left side is outside

                EdgePts(wps[i], useElev, out Vector3 l0, out Vector3 r0);
                EdgePts(wps[next], useElev, out Vector3 l1, out Vector3 r1);
                Vector3 out0 = outerIsLeft ? (l0 - r0).normalized : (r0 - l0).normalized;
                Vector3 out1 = outerIsLeft ? (l1 - r1).normalized : (r1 - l1).normalized;
                Vector3 a0 = (outerIsLeft ? l0 : r0) + out0 * 0.14f + Vector3.up * -0.015f;
                Vector3 a1 = (outerIsLeft ? l1 : r1) + out1 * 0.14f + Vector3.up * -0.015f;
                Vector3 b0 = a0 + out0 * gravelW;
                Vector3 b1 = a1 + out1 * gravelW;

                int bi = verts.Count;
                verts.Add(outerIsLeft ? b0 : a0);
                verts.Add(outerIsLeft ? a0 : b0);
                verts.Add(outerIsLeft ? b1 : a1);
                verts.Add(outerIsLeft ? a1 : b1);

                float v0 = wps[i].s_m * 0.5f;
                float v1 = wps[next].s_m * 0.5f;
                uvs.Add(new Vector2(0f, v0));
                uvs.Add(new Vector2(1.2f, v0));
                uvs.Add(new Vector2(0f, v1));
                uvs.Add(new Vector2(1.2f, v1));

                tris.Add(bi); tris.Add(bi + 2); tris.Add(bi + 1);
                tris.Add(bi + 1); tris.Add(bi + 2); tris.Add(bi + 3);
            }

            if (verts.Count == 0) return;
            var mesh = new Mesh { name = "Gravel_Traps_Mesh", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.SetVertices(verts);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            mesh = SaveMeshAsset(mesh);

            var go = new GameObject("Gravel_Traps");
            go.transform.SetParent(parent);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = matGravel;
        }

        private static void BuildShoulderRibbon(
            string name,
            Transform parent,
            TrackWaypoint[] wps,
            bool isLeft,
            float innerOff,
            float outerOff,
            float yOff,
            bool useElev,
            Material mat)
        {
            int n = wps.Length;
            var verts = new Vector3[n * 2];
            var tris = new int[n * 6];
            for (int i = 0; i < n; i++)
            {
                EdgePts(wps[i], useElev, out Vector3 l, out Vector3 r);
                Vector3 outDir = isLeft ? (l - r).normalized : (r - l).normalized;
                Vector3 anchor = isLeft ? l : r;
                Vector3 pIn = anchor + outDir * innerOff + Vector3.up * yOff;
                Vector3 pOut = anchor + outDir * outerOff + Vector3.up * yOff;
                verts[i * 2] = isLeft ? pOut : pIn;
                verts[i * 2 + 1] = isLeft ? pIn : pOut;

                int next = (i + 1) % n;
                int t = i * 6;
                tris[t] = i * 2;
                tris[t + 1] = next * 2;
                tris[t + 2] = i * 2 + 1;
                tris[t + 3] = i * 2 + 1;
                tris[t + 4] = next * 2;
                tris[t + 5] = next * 2 + 1;
            }
            var mesh = new Mesh { name = name + "_Mesh", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.vertices = verts;
            mesh.triangles = tris;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            mesh = SaveMeshAsset(mesh);
            var go = new GameObject(name);
            go.transform.SetParent(parent);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = mat;
            go.AddComponent<MeshCollider>().sharedMesh = mesh;
        }

        private static void BuildKerbs(Transform parent, TrackWaypoint[] wps, bool useElev, Material red, Material white)
        {
            BuildKerbSide("Kerbs_Left", parent, wps, true, useElev, red, white);
            BuildKerbSide("Kerbs_Right", parent, wps, false, useElev, red, white);
        }

        private static void BuildKerbSide(string name, Transform parent, TrackWaypoint[] wps, bool isLeft, bool useElev, Material red, Material white)
        {
            int n = wps.Length;
            float kerbW = 0.14f;
            float y = 0.012f;
            var verts = new List<Vector3>(n * 4);
            var trisRed = new List<int>();
            var trisWhite = new List<int>();

            for (int i = 0; i < n; i++)
            {
                int next = (i + 1) % n;
                EdgePts(wps[i], useElev, out Vector3 l0, out Vector3 r0);
                EdgePts(wps[next], useElev, out Vector3 l1, out Vector3 r1);
                Vector3 out0 = isLeft ? (l0 - r0).normalized : (r0 - l0).normalized;
                Vector3 out1 = isLeft ? (l1 - r1).normalized : (r1 - l1).normalized;
                Vector3 a0 = (isLeft ? l0 : r0) + Vector3.up * y;
                Vector3 a1 = (isLeft ? l1 : r1) + Vector3.up * y;
                Vector3 b0 = a0 + out0 * kerbW;
                Vector3 b1 = a1 + out1 * kerbW;

                int baseIdx = verts.Count;
                verts.Add(isLeft ? b0 : a0);
                verts.Add(isLeft ? a0 : b0);
                verts.Add(isLeft ? b1 : a1);
                verts.Add(isLeft ? a1 : b1);

                var target = ((i / 2) % 2 == 0) ? trisRed : trisWhite;
                target.Add(baseIdx);
                target.Add(baseIdx + 2);
                target.Add(baseIdx + 1);
                target.Add(baseIdx + 1);
                target.Add(baseIdx + 2);
                target.Add(baseIdx + 3);
            }

            var mesh = new Mesh { name = name + "_Mesh", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.SetVertices(verts);
            mesh.subMeshCount = 2;
            mesh.SetTriangles(trisRed, 0);
            mesh.SetTriangles(trisWhite, 1);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            mesh = SaveMeshAsset(mesh);

            var go = new GameObject(name);
            go.transform.SetParent(parent);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterials = new[] { red, white };
        }

        private static void BuildBarrierWall(
            string name,
            Transform parent,
            TrackWaypoint[] wps,
            bool isLeft,
            float latOffset,
            float height,
            bool useElev,
            Material mat)
        {
            int n = wps.Length;
            var verts = new Vector3[n * 4];
            var tris = new int[n * 18];
            for (int i = 0; i < n; i++)
            {
                EdgePts(wps[i], useElev, out Vector3 l, out Vector3 r);
                Vector3 outDir = isLeft ? (l - r).normalized : (r - l).normalized;
                Vector3 basePt = (isLeft ? l : r) + outDir * latOffset;
                Vector3 topPt = basePt + Vector3.up * height;

                verts[i * 4] = basePt;
                verts[i * 4 + 1] = topPt;
                verts[i * 4 + 2] = basePt + outDir * 0.04f;
                verts[i * 4 + 3] = topPt + outDir * 0.04f;

                int next = (i + 1) % n;
                int t = i * 18;
                int b0 = i * 4, t0 = i * 4 + 1, b1 = next * 4, t1 = next * 4 + 1;
                int ob0 = i * 4 + 2, ot0 = i * 4 + 3, ob1 = next * 4 + 2, ot1 = next * 4 + 3;

                if (isLeft)
                {
                    tris[t] = b0; tris[t + 1] = t0; tris[t + 2] = b1;
                    tris[t + 3] = b1; tris[t + 4] = t0; tris[t + 5] = t1;
                    tris[t + 6] = ob0; tris[t + 7] = ob1; tris[t + 8] = ot0;
                    tris[t + 9] = ob1; tris[t + 10] = ot1; tris[t + 11] = ot0;
                    tris[t + 12] = t0; tris[t + 13] = ot0; tris[t + 14] = t1;
                    tris[t + 15] = t1; tris[t + 16] = ot0; tris[t + 17] = ot1;
                }
                else
                {
                    tris[t] = b0; tris[t + 1] = b1; tris[t + 2] = t0;
                    tris[t + 3] = b1; tris[t + 4] = t1; tris[t + 5] = t0;
                    tris[t + 6] = ob0; tris[t + 7] = ot0; tris[t + 8] = ob1;
                    tris[t + 9] = ob1; tris[t + 10] = ot0; tris[t + 11] = ot1;
                    tris[t + 12] = t0; tris[t + 13] = t1; tris[t + 14] = ot0;
                    tris[t + 15] = t1; tris[t + 16] = ot1; tris[t + 17] = ot0;
                }
            }
            var mesh = new Mesh { name = name + "_Mesh", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.vertices = verts;
            mesh.triangles = tris;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            mesh = SaveMeshAsset(mesh);

            var go = new GameObject(name);
            go.transform.SetParent(parent);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = mat;
            go.AddComponent<MeshCollider>().sharedMesh = mesh;
        }

        private static void BuildStartGantry(Transform parent, TrackWaypoint w0, bool useElev, Material matGantry, Material matLine, Material matRedLight)
        {
            float y = useElev ? w0.y_elev_m : 0f;
            float span = w0.total_width_m + 1.2f;
            float cx = 0.5f * (w0.left_x + w0.right_x);

            var line = GameObject.CreatePrimitive(PrimitiveType.Cube);
            line.name = "StartFinish_Line";
            line.transform.SetParent(parent);
            line.transform.position = new Vector3(cx, y + 0.006f, 0f);
            line.transform.localScale = new Vector3(w0.total_width_m * 0.92f, 0.008f, 0.34f);
            line.GetComponent<Renderer>().sharedMaterial = matLine;
            DestroyImmediate(line.GetComponent<Collider>());

            var gantry = new GameObject("StartFinish_Gantry");
            gantry.transform.SetParent(parent);
            gantry.transform.position = new Vector3(cx, y, 0f);

            var pL = GameObject.CreatePrimitive(PrimitiveType.Cube);
            pL.name = "Gantry_Post_L";
            pL.transform.SetParent(gantry.transform, false);
            pL.transform.localPosition = new Vector3(-span * 0.5f, 0.95f, 0f);
            pL.transform.localScale = new Vector3(0.16f, 1.9f, 0.16f);
            pL.GetComponent<Renderer>().sharedMaterial = matGantry;

            var pR = GameObject.CreatePrimitive(PrimitiveType.Cube);
            pR.name = "Gantry_Post_R";
            pR.transform.SetParent(gantry.transform, false);
            pR.transform.localPosition = new Vector3(span * 0.5f, 0.95f, 0f);
            pR.transform.localScale = new Vector3(0.16f, 1.9f, 0.16f);
            pR.GetComponent<Renderer>().sharedMaterial = matGantry;

            var beam = GameObject.CreatePrimitive(PrimitiveType.Cube);
            beam.name = "Gantry_Beam";
            beam.transform.SetParent(gantry.transform, false);
            beam.transform.localPosition = new Vector3(0f, 1.82f, 0f);
            beam.transform.localScale = new Vector3(span + 0.3f, 0.28f, 0.24f);
            beam.GetComponent<Renderer>().sharedMaterial = matGantry;

            // Five classic F1/GT starting light pods
            for (int i = -2; i <= 2; i++)
            {
                var pod = GameObject.CreatePrimitive(PrimitiveType.Cube);
                pod.name = $"Gantry_LightPod_{i + 2}";
                pod.transform.SetParent(gantry.transform, false);
                pod.transform.localPosition = new Vector3(i * 0.24f, 1.66f, -0.14f);
                pod.transform.localScale = new Vector3(0.10f, 0.12f, 0.08f);
                pod.GetComponent<Renderer>().sharedMaterial = matRedLight;
                DestroyImmediate(pod.GetComponent<Collider>());
            }
        }

        private static void BuildStartFinishComplex(
            Transform parent,
            TrackWaypoint[] wps,
            bool useElev,
            Material matDeck,
            Material matRoof,
            Material matAccent,
            Material matSteel,
            Material matLamp,
            Material matBanner)
        {
            var complex = new GameObject("StartFinish_Grandstand_Complex");
            complex.transform.SetParent(parent);
            var w0 = wps[0];
            float y = useElev ? w0.y_elev_m : 0f;

            // Main Grandstand (left side of start straight)
            Vector3 gsPos = new Vector3(w0.left_x - 3.6f, y, 4.0f);
            if (IsClearOfTrack(gsPos, wps, 1.8f))
            {
                var gs = new GameObject("Grandstand_Main");
                gs.transform.SetParent(complex.transform);
                gs.transform.position = gsPos;
                for (int step = 0; step < 4; step++)
                {
                    var tier = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    tier.name = $"Grandstand_Tier_{step}";
                    tier.transform.SetParent(gs.transform, false);
                    tier.transform.localPosition = new Vector3(-step * 0.55f, 0.25f + step * 0.35f, 0f);
                    tier.transform.localScale = new Vector3(0.65f, 0.35f, 11.5f);
                    tier.GetComponent<Renderer>().sharedMaterial = step % 2 == 0 ? matDeck : matAccent;
                }
                var roof = GameObject.CreatePrimitive(PrimitiveType.Cube);
                roof.name = "Grandstand_Roof";
                roof.transform.SetParent(gs.transform, false);
                roof.transform.localPosition = new Vector3(-0.75f, 2.35f, 0f);
                roof.transform.localScale = new Vector3(2.8f, 0.14f, 12.2f);
                roof.GetComponent<Renderer>().sharedMaterial = matRoof;

                for (int p = -1; p <= 1; p++)
                {
                    var pil = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    pil.name = $"Grandstand_Pillar_{p + 1}";
                    pil.transform.SetParent(gs.transform, false);
                    pil.transform.localPosition = new Vector3(-1.9f, 1.2f, p * 5.0f);
                    pil.transform.localScale = new Vector3(0.18f, 2.4f, 0.18f);
                    pil.GetComponent<Renderer>().sharedMaterial = matSteel;
                }
            }

            // Pit Wall & Timing Tower (right side of start straight)
            Vector3 pitPos = new Vector3(w0.right_x + 1.8f, y, 5.0f);
            if (IsClearOfTrack(pitPos, wps, 0.8f))
            {
                var wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
                wall.name = "PitWall_Main";
                wall.transform.SetParent(complex.transform);
                wall.transform.position = new Vector3(pitPos.x, y + 0.28f, pitPos.z);
                wall.transform.localScale = new Vector3(0.18f, 0.56f, 14.0f);
                wall.GetComponent<Renderer>().sharedMaterial = matStandWhiteSafe(matRoof);

                var banner = GameObject.CreatePrimitive(PrimitiveType.Cube);
                banner.name = "PitWall_Banner";
                banner.transform.SetParent(complex.transform);
                banner.transform.position = new Vector3(pitPos.x - 0.11f, y + 0.30f, pitPos.z);
                banner.transform.localScale = new Vector3(0.03f, 0.38f, 11.5f);
                banner.GetComponent<Renderer>().sharedMaterial = matBanner;
                DestroyImmediate(banner.GetComponent<Collider>());

                var tower = GameObject.CreatePrimitive(PrimitiveType.Cube);
                tower.name = "Grandstand_TimingTower";
                tower.transform.SetParent(complex.transform);
                tower.transform.position = new Vector3(pitPos.x + 1.6f, y + 1.8f, 2.0f);
                tower.transform.localScale = new Vector3(1.4f, 3.6f, 1.8f);
                tower.GetComponent<Renderer>().sharedMaterial = matDeck;
            }

            // Floodlight poles along main straight approaching Turn 1
            for (int i = 6; i < Mathf.Min(80, wps.Length); i += 22)
            {
                var w = wps[i];
                float wy = useElev ? w.y_elev_m : 0f;
                Vector3 polePos = new Vector3(w.right_x + 2.1f, wy, w.right_z);
                if (!IsClearOfTrack(polePos, wps, 1.1f)) continue;

                var pole = new GameObject($"Floodlight_Pole_{i}");
                pole.transform.SetParent(complex.transform);
                pole.transform.position = polePos;
                var mast = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                mast.name = "Pole_Mast";
                mast.transform.SetParent(pole.transform, false);
                mast.transform.localPosition = new Vector3(0f, 1.8f, 0f);
                mast.transform.localScale = new Vector3(0.10f, 1.8f, 0.10f);
                mast.GetComponent<Renderer>().sharedMaterial = matSteel;

                var head = GameObject.CreatePrimitive(PrimitiveType.Cube);
                head.name = "Pole_Lamp";
                head.transform.SetParent(pole.transform, false);
                head.transform.localPosition = new Vector3(-0.22f, 3.55f, 0f);
                head.transform.localScale = new Vector3(0.36f, 0.16f, 0.55f);
                head.GetComponent<Renderer>().sharedMaterial = matLamp;
                DestroyImmediate(head.GetComponent<Collider>());
            }
        }

        private static Material matStandWhiteSafe(Material m) => m;

        private static void BuildSponsorBillboards(Transform parent, TrackWaypoint[] wps, bool useElev, Material[] bbMats, Material matSteel)
        {
            var group = new GameObject("Sponsor_Billboards");
            group.transform.SetParent(parent);
            int n = wps.Length;
            int count = 0;

            for (int i = 16; i < n; i += 38)
            {
                var w = wps[i];
                bool placeLeft = (Mathf.Abs(w.curvature_1pm) > 0.08f) ? (w.curvature_1pm > 0f) : ((count % 2) == 0);
                EdgePts(w, useElev, out Vector3 l, out Vector3 r);
                Vector3 outDir = placeLeft ? (l - r).normalized : (r - l).normalized;
                Vector3 anchor = placeLeft ? l : r;
                Vector3 pos = anchor + outDir * 1.95f;
                if (!IsClearOfTrack(pos, wps, 1.0f)) continue;

                float y = useElev ? w.y_elev_m : 0f;
                pos.y = y;

                var bb = new GameObject($"Billboard_{count:D2}");
                bb.transform.SetParent(group.transform);
                bb.transform.position = pos;
                // Face slightly inward toward oncoming track traffic
                Vector3 toTrack = -outDir;
                Vector3 backAlongTrack = new Vector3(-Mathf.Sin(w.heading_rad), 0f, -Mathf.Cos(w.heading_rad));
                Vector3 faceDir = (toTrack * 0.72f + backAlongTrack * 0.28f).normalized;
                bb.transform.rotation = Quaternion.LookRotation(faceDir, Vector3.up);

                var panel = GameObject.CreatePrimitive(PrimitiveType.Cube);
                panel.name = "Billboard_Panel";
                panel.transform.SetParent(bb.transform, false);
                panel.transform.localPosition = new Vector3(0f, 0.44f, 0f);
                panel.transform.localScale = new Vector3(1.65f, 0.56f, 0.06f);
                panel.GetComponent<Renderer>().sharedMaterial = bbMats[count % bbMats.Length];

                for (int leg = -1; leg <= 1; leg += 2)
                {
                    var post = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    post.name = leg < 0 ? "Billboard_LegL" : "Billboard_LegR";
                    post.transform.SetParent(bb.transform, false);
                    post.transform.localPosition = new Vector3(leg * 0.62f, 0.22f, 0f);
                    post.transform.localScale = new Vector3(0.06f, 0.44f, 0.06f);
                    post.GetComponent<Renderer>().sharedMaterial = matSteel;
                }
                count++;
            }
        }

        private static void BuildCornerBrakeMarkersAndTireStacks(
            Transform parent,
            TrackWaypoint[] wps,
            bool useElev,
            Material matBrake,
            Material matSteel,
            Material matRed,
            Material matWhite)
        {
            var markerGroup = new GameObject("Brake_Markers");
            markerGroup.transform.SetParent(parent);
            var tireGroup = new GameObject("Tire_Stacks");
            tireGroup.transform.SetParent(parent);

            int[] sharpIdx = { 81, 192, 323, 440, 640, 864, 916 };
            int placed = 0;
            foreach (int rawIdx in sharpIdx)
            {
                if (rawIdx >= wps.Length) continue;
                var wCorner = wps[rawIdx];
                bool outerLeft = wCorner.curvature_1pm > 0f;

                // Distance brake marker boards ahead of braking zone (~10m & ~5m)
                foreach (int backSteps in new[] { 20, 10 })
                {
                    int mi = (rawIdx - backSteps + wps.Length) % wps.Length;
                    var wm = wps[mi];
                    EdgePts(wm, useElev, out Vector3 ml, out Vector3 mr);
                    Vector3 outM = outerLeft ? (ml - mr).normalized : (mr - ml).normalized;
                    Vector3 mp = (outerLeft ? ml : mr) + outM * 0.95f;
                    if (!IsClearOfTrack(mp, wps, 0.55f)) continue;
                    mp.y = useElev ? wm.y_elev_m : 0f;

                    var board = new GameObject($"Billboard_Brake_{mi}");
                    board.transform.SetParent(markerGroup.transform);
                    board.transform.position = mp;
                    Vector3 faceBack = new Vector3(-Mathf.Sin(wm.heading_rad), 0f, -Mathf.Cos(wm.heading_rad));
                    board.transform.rotation = Quaternion.LookRotation(faceBack, Vector3.up);

                    var face = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    face.name = "BrakeBoard";
                    face.transform.SetParent(board.transform, false);
                    face.transform.localPosition = new Vector3(0f, 0.36f, 0f);
                    face.transform.localScale = new Vector3(0.42f, 0.42f, 0.04f);
                    face.GetComponent<Renderer>().sharedMaterial = matBrake;

                    var leg = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    leg.name = "BrakeLeg";
                    leg.transform.SetParent(board.transform, false);
                    leg.transform.localPosition = new Vector3(0f, 0.16f, 0f);
                    leg.transform.localScale = new Vector3(0.05f, 0.32f, 0.05f);
                    leg.GetComponent<Renderer>().sharedMaterial = matSteel;
                }

                // Red/White tire stack barrier safely at outer edge of gravel trap
                for (int off = -6; off <= 6; off += 3)
                {
                    int ti = (rawIdx + off + wps.Length) % wps.Length;
                    var wt = wps[ti];
                    EdgePts(wt, useElev, out Vector3 tl, out Vector3 tr);
                    Vector3 outT = outerLeft ? (tl - tr).normalized : (tr - tl).normalized;
                    Vector3 tp = (outerLeft ? tl : tr) + outT * 2.55f;
                    if (!IsClearOfTrack(tp, wps, 1.4f)) continue;
                    tp.y = useElev ? wt.y_elev_m : 0f;

                    var stack = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                    stack.name = $"TireStack_{placed:D2}";
                    stack.transform.SetParent(tireGroup.transform);
                    stack.transform.position = tp + Vector3.up * 0.24f;
                    stack.transform.localScale = new Vector3(0.42f, 0.24f, 0.42f);
                    stack.GetComponent<Renderer>().sharedMaterial = (placed % 2 == 0) ? matRed : matWhite;
                    placed++;
                }
            }
        }

        private static void BuildRoadsideCones(Transform parent, TrackWaypoint[] wps, bool useElev, Mesh coneMesh, Material matCone)
        {
            var group = new GameObject("Roadside_Cones");
            group.transform.SetParent(parent);
            int[] coneIndices = { 18, 28, 38, 72, 92, 182, 204, 312, 430, 628, 650, 854, 906, 926 };
            int count = 0;
            foreach (int idx in coneIndices)
            {
                if (idx >= wps.Length) continue;
                var w = wps[idx];
                bool outerLeft = w.curvature_1pm >= 0f;
                EdgePts(w, useElev, out Vector3 l, out Vector3 r);
                Vector3 outDir = outerLeft ? (l - r).normalized : (r - l).normalized;
                Vector3 pos = (outerLeft ? l : r) + outDir * 0.58f;
                if (!IsClearOfTrack(pos, wps, 0.35f)) continue;
                pos.y = useElev ? w.y_elev_m : 0f;

                var cone = new GameObject($"Cone_{count:D2}");
                cone.transform.SetParent(group.transform);
                cone.transform.position = pos;
                cone.AddComponent<MeshFilter>().sharedMesh = coneMesh;
                cone.AddComponent<MeshRenderer>().sharedMaterial = matCone;
                var col = cone.AddComponent<CapsuleCollider>();
                col.radius = 0.08f;
                col.height = 0.26f;
                col.center = new Vector3(0f, 0.13f, 0f);
                count++;
            }
        }

        private static void BuildEifelPineForest(
            Transform parent,
            TrackWaypoint[] wps,
            bool useElev,
            Mesh pineConeMesh,
            Material matTrunk,
            Material matDark,
            Material matMid)
        {
            var forest = new GameObject("Eifel_Pine_Forest");
            forest.transform.SetParent(parent);
            var rng = new System.Random(2026);
            int placed = 0;
            int targetTrees = 185;

            for (int attempt = 0; attempt < 900 && placed < targetTrees; attempt++)
            {
                int idx = rng.Next(0, wps.Length);
                var w = wps[idx];
                bool sideLeft = rng.NextDouble() < 0.5;
                float distOut = 3.5f + (float)rng.NextDouble() * 12.5f;
                EdgePts(w, useElev, out Vector3 l, out Vector3 r);
                Vector3 outDir = sideLeft ? (l - r).normalized : (r - l).normalized;
                Vector3 pos = (sideLeft ? l : r) + outDir * distOut;

                // Keep trees cleanly outside ALL track loops and gravel traps
                if (!IsClearOfTrack(pos, wps, 2.75f)) continue;
                pos.y = useElev ? w.y_elev_m : 0f;

                float s = 0.78f + (float)rng.NextDouble() * 0.85f;
                var tree = new GameObject($"Tree_Pine_{placed:D3}");
                tree.transform.SetParent(forest.transform);
                tree.transform.position = pos;
                tree.transform.rotation = Quaternion.Euler(0f, (float)rng.NextDouble() * 360f, 0f);

                var trunk = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                trunk.name = "Tree_Trunk";
                trunk.transform.SetParent(tree.transform, false);
                trunk.transform.localPosition = new Vector3(0f, 0.55f * s, 0f);
                trunk.transform.localScale = new Vector3(0.20f * s, 0.55f * s, 0.20f * s);
                trunk.GetComponent<Renderer>().sharedMaterial = matTrunk;

                // 3 stacked pine foliage tiers
                float[] tierY = { 0.85f, 1.55f, 2.25f };
                float[] tierR = { 1.45f, 1.15f, 0.80f };
                float[] tierH = { 1.25f, 1.10f, 0.95f };
                for (int t = 0; t < 3; t++)
                {
                    var tier = new GameObject($"Foliage_{t}");
                    tier.transform.SetParent(tree.transform, false);
                    tier.transform.localPosition = new Vector3(0f, tierY[t] * s, 0f);
                    tier.transform.localScale = new Vector3(tierR[t] * s, tierH[t] * s, tierR[t] * s);
                    tier.AddComponent<MeshFilter>().sharedMesh = pineConeMesh;
                    tier.AddComponent<MeshRenderer>().sharedMaterial = (t % 2 == 0) ? matDark : matMid;
                }
                placed++;
            }
            Debug.Log($"[RCSimNurb] Placed {placed} Eifel pine trees safely outside track bounds.");
        }

        private static GameObject CreateAckermannCar(Transform parent, Vector3 pos, Quaternion rot, Material matBody, Material matTire)
        {
            var car = new GameObject("RC_Car_1_10_Blind");
            car.transform.SetParent(parent);
            car.transform.SetPositionAndRotation(pos, rot);

            int ignoreLayer = LayerMask.NameToLayer("Ignore Raycast");
            if (ignoreLayer >= 0) car.layer = ignoreLayer;

            var rb = car.AddComponent<Rigidbody>();
            rb.mass = 3.5f;
            rb.interpolation = RigidbodyInterpolation.Interpolate;

            var chassis = GameObject.CreatePrimitive(PrimitiveType.Cube);
            chassis.name = "Chassis";
            chassis.transform.SetParent(car.transform, false);
            chassis.transform.localPosition = new Vector3(0f, 0.06f, 0f);
            chassis.transform.localScale = new Vector3(0.28f, 0.10f, 0.48f);
            chassis.GetComponent<Renderer>().sharedMaterial = matBody;
            if (ignoreLayer >= 0) chassis.layer = ignoreLayer;

            var ctrl = car.AddComponent<AckermannCarController>();
            float halfW = 0.155f;
            float halfL = 0.165f;
            float wheelR = 0.055f;

            ctrl.frontLeftCollider = AddWheel(car.transform, "FL", new Vector3(-halfW, 0.02f, halfL), wheelR, matTire, ignoreLayer, out Transform mFL);
            ctrl.frontRightCollider = AddWheel(car.transform, "FR", new Vector3(halfW, 0.02f, halfL), wheelR, matTire, ignoreLayer, out Transform mFR);
            ctrl.rearLeftCollider = AddWheel(car.transform, "RL", new Vector3(-halfW, 0.02f, -halfL), wheelR, matTire, ignoreLayer, out Transform mRL);
            ctrl.rearRightCollider = AddWheel(car.transform, "RR", new Vector3(halfW, 0.02f, -halfL), wheelR, matTire, ignoreLayer, out Transform mRR);
            ctrl.frontLeftMesh = mFL;
            ctrl.frontRightMesh = mFR;
            ctrl.rearLeftMesh = mRL;
            ctrl.rearRightMesh = mRR;

            var lidarGo = new GameObject("Lidar2D_Sensor");
            lidarGo.transform.SetParent(car.transform, false);
            lidarGo.transform.localPosition = new Vector3(0f, 0.17f, 0.10f);
            var lidar = lidarGo.AddComponent<Lidar2DSensor>();
            lidar.hitMask = ignoreLayer >= 0 ? ~(1 << ignoreLayer) : ~0;

            // Slight downward tilt (5 deg) so BEV trapezoid captures both white track-limit lines cleanly
            var camGo = new GameObject("FrontCamera_Sensor");
            camGo.transform.SetParent(car.transform, false);
            camGo.transform.localPosition = new Vector3(0f, 0.21f, 0.18f);
            camGo.transform.localRotation = Quaternion.Euler(5f, 0f, 0f);
            var cam = camGo.AddComponent<Camera>();
            cam.fieldOfView = 64f;
            cam.nearClipPlane = 0.04f;
            cam.farClipPlane = 180f;
            var frontCam = camGo.AddComponent<FrontCameraSensor>();

            var tracker = car.AddComponent<LapTimerAndCollisionTracker>();
            tracker.car = ctrl;

            var bridge = car.AddComponent<AutoDriveSensorBridge>();
            bridge.car = ctrl;
            bridge.lidar = lidar;
            bridge.frontCamera = frontCam;
            bridge.lapTracker = tracker;
            tracker.bridge = bridge;

            return car;
        }

        private static WheelCollider AddWheel(
            Transform parent,
            string label,
            Vector3 localPos,
            float radius,
            Material matTire,
            int layer,
            out Transform visualMesh)
        {
            var wcGo = new GameObject("WC_" + label);
            wcGo.transform.SetParent(parent, false);
            wcGo.transform.localPosition = localPos;
            if (layer >= 0) wcGo.layer = layer;

            var wc = wcGo.AddComponent<WheelCollider>();
            wc.radius = radius;
            wc.suspensionDistance = 0.05f;
            var spring = wc.suspensionSpring;
            spring.spring = 450f;
            spring.damper = 45f;
            spring.targetPosition = 0.5f;
            wc.suspensionSpring = spring;

            var vis = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            vis.name = "WheelVis_" + label;
            vis.transform.SetParent(parent, false);
            vis.transform.localPosition = localPos;
            vis.transform.localRotation = Quaternion.Euler(0f, 0f, 90f);
            vis.transform.localScale = new Vector3(radius * 2f, 0.025f, radius * 2f);
            vis.GetComponent<Renderer>().sharedMaterial = matTire;
            if (layer >= 0) vis.layer = layer;
            DestroyImmediate(vis.GetComponent<Collider>());
            visualMesh = vis.transform;

            return wc;
        }
    }
}
#endif
