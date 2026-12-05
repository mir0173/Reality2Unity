using UnityEngine;
using UnityEngine.SceneManagement;

[RequireComponent(typeof(CharacterController))]
public sealed class PhotoMapWalk : MonoBehaviour
{
    [SerializeField] private Camera view;
    private CharacterController controller;
    private Vector3 start;
    private float pitch;
    private float verticalSpeed;

    public void SetView(Camera cameraView)
    {
        view = cameraView;
    }

    private void Awake()
    {
        controller = GetComponent<CharacterController>();
        start = transform.position;
        pitch = view.transform.localEulerAngles.x;
    }

    private void Start()
    {
        if (System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-verifyDemo") < 0)
            return;
        var terrain = Terrain.activeTerrain;
        var detail = GameObject.Find("Reconstructed surface");
        bool supported = terrain && terrain.GetComponent<TerrainCollider>().Raycast(
            new Ray(start + Vector3.up * 2f, Vector3.down), out _, 4f);
        if (!supported || !detail || !detail.GetComponent<MeshCollider>().sharedMesh)
        {
            Debug.LogError("Demo scene is missing a supported spawn or collision mesh.");
            Application.Quit(1);
            return;
        }

        Scene scene = SceneManager.GetActiveScene();
        Debug.Log($"Verified runtime scene {scene.name}: player, Terrain and mesh colliders.");
        if (scene.buildIndex + 1 < SceneManager.sceneCountInBuildSettings)
            SceneManager.LoadScene(scene.buildIndex + 1);
        else
            Application.Quit();
    }

    private void Update()
    {
        if (Input.GetKeyDown(KeyCode.Tab) && SceneManager.sceneCountInBuildSettings > 1)
        {
            int next = (SceneManager.GetActiveScene().buildIndex + 1) % SceneManager.sceneCountInBuildSettings;
            SceneManager.LoadScene(next);
            return;
        }
        if (Input.GetKeyDown(KeyCode.Escape))
            SetCursor(false);
        if (Input.GetMouseButtonDown(0))
            SetCursor(true);
        if (Input.GetKeyDown(KeyCode.R) || transform.position.y < start.y - 8f)
        {
            controller.enabled = false;
            transform.SetPositionAndRotation(start, Quaternion.identity);
            view.transform.localRotation = Quaternion.Euler(5f, 0f, 0f);
            controller.enabled = true;
            pitch = 5f;
            verticalSpeed = 0f;
        }
        if (Cursor.lockState == CursorLockMode.Locked)
        {
            transform.Rotate(0f, Input.GetAxis("Mouse X") * 2f, 0f);
            pitch = Mathf.Clamp(pitch - Input.GetAxis("Mouse Y") * 2f, -85f, 85f);
            view.transform.localRotation = Quaternion.Euler(pitch, 0f, 0f);
        }
        var local = Vector3.ClampMagnitude(new Vector3(Input.GetAxisRaw("Horizontal"), 0f,
            Input.GetAxisRaw("Vertical")), 1f);
        verticalSpeed = controller.isGrounded ? -1f : verticalSpeed - 9.81f * Time.deltaTime;
        var displacement = transform.TransformDirection(local) * 2.3f;
        displacement.y = verticalSpeed;
        controller.Move(displacement * Time.deltaTime);
    }

    private static void SetCursor(bool locked)
    {
        Cursor.lockState = locked ? CursorLockMode.Locked : CursorLockMode.None;
        Cursor.visible = !locked;
    }

    private void OnDisable()
    {
        SetCursor(false);
    }
}
