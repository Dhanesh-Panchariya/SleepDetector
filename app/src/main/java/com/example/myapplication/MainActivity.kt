package com.example.myapplication

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.YuvImage
import android.media.MediaPlayer
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import kotlin.math.hypot

class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var faceLandmarker: FaceLandmarker
    private val executor = Executors.newSingleThreadExecutor()
    private var lastBeepTime = 0L
    private val BEEP_COOLDOWN = 2000  // 2 seconds

    // 🔊 Sound
    private lateinit var mediaPlayer: MediaPlayer

    // ---------- THRESHOLDS ----------
    private val EYE_THRESH = 0.15f
    private val MOUTH_THRESH = 0.6f
    private val HEAD_TILT_THRESH = 20f
    private val HEAD_NOD_THRESH = 30f
    private var nodFrames = 0
    private val EYE_FRAMES = 15
    private var tiltFrames = 0
    private var yawnFrames = 0
    private var eyeCounter = 0
    private var fatigueScore = 0

    // ---------- LANDMARK INDEX ----------
    private val LEFT_EYE = listOf(33,160,158,133,153,144)
    private val RIGHT_EYE = listOf(362,385,387,263,373,380)
    private val MOUTH = listOf(61,81,13,311,291,308,14,178)

    private val NOSE = 1
    private val LEFT_FACE = 234
    private val RIGHT_FACE = 454
    private val LEFT_EYE_TOP = 159
    private val RIGHT_EYE_TOP = 386

    private var eyeClosedFrames = 0
    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)

        mediaPlayer = MediaPlayer.create(this, R.raw.beep)

        setupFaceLandmarker()
        requestPermission()
    }

    private fun setupFaceLandmarker() {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setResultListener { result, _ ->
                processFace(result)
            }
            .setErrorListener { error ->
                Log.e("FACE_ERROR", error.message ?: "Error")
            }
            .build()

        faceLandmarker = FaceLandmarker.createFromOptions(this, options)
    }

    private fun requestPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        } else {
            startCamera()
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(executor) { imageProxy ->

                val bitmap = imageProxyToBitmap(imageProxy)

                if (bitmap != null) {
                    val mpImage = BitmapImageBuilder(bitmap).build()

                    val options = ImageProcessingOptions.builder()
                        .setRotationDegrees(imageProxy.imageInfo.rotationDegrees)
                        .build()

                    faceLandmarker.detectAsync(
                        mpImage,
                        options,
                        imageProxy.imageInfo.timestamp
                    )
                }

                imageProxy.close()
            }

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_FRONT_CAMERA,
                preview,
                analysis
            )

        }, ContextCompat.getMainExecutor(this))
    }

    // ---------- IMAGE CONVERSION ----------
    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        return try {
            val yBuffer = image.planes[0].buffer
            val uBuffer = image.planes[1].buffer
            val vBuffer = image.planes[2].buffer

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)

            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
            val out = ByteArrayOutputStream()
            yuvImage.compressToJpeg(
                android.graphics.Rect(0, 0, image.width, image.height),
                100,
                out
            )

            val imageBytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)

        } catch (e: Exception) {
            Log.e("BITMAP_ERROR", "Conversion failed", e)
            null
        }
    }

    // ---------- CORE LOGIC ----------
    private fun processFace(result: FaceLandmarkerResult) {
        if (result.faceLandmarks().isEmpty()) return

        val face = result.faceLandmarks()[0]

        fun getPoint(i: Int): Pair<Float, Float> {
            val lm = face[i]
            return Pair(lm.x(), lm.y())
        }

        fun distance(p1: Pair<Float, Float>, p2: Pair<Float, Float>): Float {
            return hypot(p1.first - p2.first, p1.second - p2.second)
        }

        fun eyeAspectRatio(indices: List<Int>): Float {
            val p = indices.map { getPoint(it) }
            val A = distance(p[1], p[5])
            val B = distance(p[2], p[4])
            val C = distance(p[0], p[3])
            return (A + B) / (2 * C)
        }

        fun mouthRatio(indices: List<Int>): Float {
            val p = indices.map { getPoint(it) }
            val A = distance(p[1], p[7])
            val B = distance(p[2], p[6])
            val C = distance(p[3], p[5])
            val D = distance(p[0], p[4])
            return (A + B + C) / (3 * D)
        }

        val EAR = (eyeAspectRatio(LEFT_EYE) + eyeAspectRatio(RIGHT_EYE)) / 2
        val MAR = mouthRatio(MOUTH)

        val leftFace = getPoint(LEFT_FACE)
        val rightFace = getPoint(RIGHT_FACE)
        val headTilt = kotlin.math.abs(leftFace.second - rightFace.second) * previewView.height

        val nose = getPoint(NOSE)
        val leftEyeTop = getPoint(LEFT_EYE_TOP)
        val rightEyeTop = getPoint(RIGHT_EYE_TOP)

        val eyeLevel = (leftEyeTop.second + rightEyeTop.second) / 2
        val headPitch = (nose.second - eyeLevel) * previewView.height

        // ---------- FATIGUE LOGIC ----------
        fatigueScore = maxOf(0, fatigueScore - 1)
        if (EAR < EYE_THRESH) {
            eyeClosedFrames++
        } else {
            eyeClosedFrames = 0
        }

        if (eyeClosedFrames > 15) {   // ~0.5 sec
            fatigueScore += 2
        }
//        if (eyeCounter > EYE_FRAMES) {
//            fatigueScore += 2
//        }

        if (MAR > MOUTH_THRESH) {
            Log.d("FATIGUE", "Yawning detected")
        }

        if (headTilt > HEAD_TILT_THRESH) {
            tiltFrames++
        } else {
            tiltFrames = 0
        }

        if (tiltFrames > 10) {
            fatigueScore += 1
        }

        if (headPitch > HEAD_NOD_THRESH) {
            nodFrames++
        } else {
            nodFrames = 0
        }

        if (nodFrames > 10) {
            fatigueScore += 2
        }

        if (fatigueScore > 8) {
            Log.d("FATIGUE", "DROWSINESS ALERT")
            playBeep()
            fatigueScore = 0
        }
        Log.d("HEAD", "Tilt: $headTilt  Pitch: $headPitch")
        Log.d("METRICS", "EAR: $EAR  MAR: $MAR  Score: $fatigueScore")
    }

    private fun playBeep() {
        val currentTime = System.currentTimeMillis()

        if (currentTime - lastBeepTime > BEEP_COOLDOWN) {
            if (!mediaPlayer.isPlaying) {
                mediaPlayer.start()
                lastBeepTime = currentTime
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
        if (::faceLandmarker.isInitialized) {
            faceLandmarker.close()
        }
    }
}