using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

public static class PhotoMapScene
{
    private const string MapInputs = "Assets/MapInputs";
    private const string Generated = "Assets/Generated";

    [Serializable]
    private sealed class Map
    {
        public Ground terrain;
    }

    [Serializable]
    private sealed class Ground
    {
        public float[] origin;
        public float[] size;
        public float[] spawn;
    }

    [MenuItem("Reality2Unity/Generate scenes from map inputs")]
    public static void BuildAll()
    {
        if (!Directory.Exists(MapInputs))
            throw new DirectoryNotFoundException("Generate map inputs from Python first.");
        foreach (string input in Directory.GetDirectories(MapInputs))
            if (File.Exists(Path.Combine(input, "map.json")))
                Build(input.Replace(Path.DirectorySeparatorChar, '/'));
    }

    public static void BuildSelected()
    {
        string name = RequiredArgument("-mapName");
        if (name != Path.GetFileName(name) || name == "." || name == "..")
            throw new ArgumentException("Map name must be one folder name.");
        Build($"{MapInputs}/{name}");
    }

    public static void BuildWindowsDemo()
    {
        if (!Directory.Exists(Generated))
            throw new DirectoryNotFoundException("Generate Unity scenes before building the demo.");
        string[] scenes = Directory.GetFiles(Generated, "*.unity", SearchOption.AllDirectories)
            .Select(path => path.Replace(Path.DirectorySeparatorChar, '/')).OrderBy(path => path).ToArray();
        if (scenes.Length == 0)
            throw new InvalidOperationException("No generated scene is available to build.");
        string destination = RequiredArgument("-demoOutput");
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(destination)));
        BuildReport report = BuildPipeline.BuildPlayer(scenes, destination, BuildTarget.StandaloneWindows64,
            BuildOptions.None);
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException($"Windows build failed: {report.summary.result}.");
    }

    private static string RequiredArgument(string flag)
    {
        string[] args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, flag);
        if (index < 0 || index + 1 >= args.Length)
            throw new ArgumentException($"Pass {flag} followed by its value.");
        return args[index + 1];
    }

    private static void Build(string input)
    {
        string name = Path.GetFileName(input);
        string generated = $"{Generated}/{name}/";
        Directory.CreateDirectory(generated);
        AssetDatabase.Refresh();
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var setup = JsonUtility.FromJson<Map>(File.ReadAllText(input + "/map.json")).terrain;
        var terrain = CreateTerrain(input, generated, setup);
        CreateMesh(input, generated);

        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = Color.white;
        var sun = new GameObject("Directional light").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.transform.rotation = Quaternion.Euler(55f, -20f, 0f);
        sun.intensity = .55f;

        var player = new GameObject("Photo map walk");
        var capsule = player.AddComponent<CharacterController>();
        capsule.height = 1.72f;
        capsule.radius = .23f;
        capsule.center = Vector3.up * .86f;
        capsule.stepOffset = .28f;
        var spawn = new Vector3(setup.spawn[0], 0f, setup.spawn[1]);
        spawn.y = terrain.SampleHeight(spawn) + terrain.transform.position.y + .035f;
        player.transform.position = spawn;
        var camera = new GameObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.transform.SetParent(player.transform, false);
        camera.transform.localPosition = Vector3.up * 1.65f;
        camera.transform.localRotation = Quaternion.Euler(5f, 0f, 0f);
        camera.fieldOfView = 62f;
        camera.nearClipPlane = .04f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color32(210, 222, 232, 255);
        player.AddComponent<PhotoMapWalk>().SetView(camera);
        Physics.SyncTransforms();
        if (!terrain.GetComponent<TerrainCollider>().Raycast(
                new Ray(spawn + Vector3.up * 2f, Vector3.down), out _, 4f))
            throw new InvalidOperationException("The automatically selected spawn has no Terrain underneath.");

        string scenePath = generated + name + ".unity";
        if (!EditorSceneManager.SaveScene(scene, scenePath))
            throw new IOException($"Could not save {scenePath}.");
        AssetDatabase.SaveAssets();
        Debug.Log($"Validated {name}: Terrain, reconstructed surface, and a supported walking spawn.");

        if (Array.IndexOf(Environment.GetCommandLineArgs(), "-captureMap") >= 0)
            Capture(camera, name);
    }

    private static Terrain CreateTerrain(string input, string generated, Ground setup)
    {
        using var file = new BinaryReader(File.OpenRead(input + "/ground.bytes"));
        int n = file.ReadInt32();
        var heights = new float[n, n];
        var surface = new bool[n - 1, n - 1];
        for (int z = 0; z < n; z++)
            for (int x = 0; x < n; x++)
                heights[z, x] = file.ReadSingle();
        for (int z = 0; z < n - 1; z++)
            for (int x = 0; x < n - 1; x++)
                surface[z, x] = file.ReadByte() != 0;
        var data = new TerrainData { heightmapResolution = n, alphamapResolution = 32 };
        data.size = new Vector3(setup.size[0], setup.size[1], setup.size[2]);
        data.SetHeights(0, 0, heights);
        data.SetHoles(0, 0, surface);
        var layer = new TerrainLayer
        {
            diffuseTexture = AssetDatabase.LoadAssetAtPath<Texture2D>(input + "/ground.jpg"),
            tileSize = new Vector2(data.size.x, data.size.z)
        };
        AssetDatabase.CreateAsset(layer, generated + "Ground.terrainlayer");
        data.terrainLayers = new[] { layer };
        var weights = new float[32, 32, 1];
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++)
                weights[y, x, 0] = 1f;
        data.SetAlphamaps(0, 0, weights);
        AssetDatabase.CreateAsset(data, generated + "Terrain.asset");
        var ground = Terrain.CreateTerrainGameObject(data);
        ground.name = "Reconstructed Terrain";
        ground.transform.position = new Vector3(setup.origin[0], setup.origin[1], setup.origin[2]);
        return ground.GetComponent<Terrain>();
    }

    private static void CreateMesh(string input, string generated)
    {
        using var file = new BinaryReader(File.OpenRead(input + "/detail.bytes"));
        var vertices = new Vector3[file.ReadInt32()];
        var indices = new int[file.ReadInt32()];
        var colors = new Color32[vertices.Length];
        for (int i = 0; i < vertices.Length; i++)
            vertices[i] = new Vector3(file.ReadSingle(), file.ReadSingle(), file.ReadSingle());
        for (int i = 0; i < colors.Length; i++)
            colors[i] = new Color32(file.ReadByte(), file.ReadByte(), file.ReadByte(), 255);
        for (int i = 0; i < indices.Length; i++)
            indices[i] = file.ReadInt32();
        var mesh = new Mesh
        {
            indexFormat = IndexFormat.UInt32, vertices = vertices, colors32 = colors, triangles = indices
        };
        mesh.RecalculateBounds();
        AssetDatabase.CreateAsset(mesh, generated + "Surface.asset");
        var material = new Material(Shader.Find("Reality2Unity/Photo Surface"));
        AssetDatabase.CreateAsset(material, generated + "Surface.mat");
        var item = new GameObject("Reconstructed surface");
        item.AddComponent<MeshFilter>().sharedMesh = mesh;
        item.AddComponent<MeshRenderer>().sharedMaterial = material;
        var collider = item.AddComponent<MeshCollider>();
        collider.sharedMesh = mesh;
    }

    private static void Capture(Camera camera, string name)
    {
        const int width = 1050, height = 700;
        var target = new RenderTexture(width, height, 24);
        var image = new Texture2D(width, height, TextureFormat.RGB24, false);
        camera.targetTexture = target;
        camera.Render();
        RenderTexture.active = target;
        image.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        image.Apply();
        File.WriteAllBytes(name + ".png", image.EncodeToPNG());
        RenderTexture.active = null;
        camera.targetTexture = null;
        UnityEngine.Object.DestroyImmediate(image);
        UnityEngine.Object.DestroyImmediate(target);
    }
}
