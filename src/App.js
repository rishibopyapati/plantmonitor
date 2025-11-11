import React, { useRef, useState, useEffect } from "react";
import Webcam from "react-webcam";
import * as tf from "@tensorflow/tfjs"; 
import "./index.css";
import "./App.css";

// ----------------------------------------------------------------------
// ✅ MODEL CONFIGURATION (Updated to confirm Healthy and Stressed)
// ----------------------------------------------------------------------
const MODEL_URL = "/tfjs_converted_model/model.json"; 
const MODEL_INPUT_SIZE = 128; 
// Define the two possible outcomes (Healthy or Stressed/Unhealthy)
const CLASS_LABELS = ["Healthy", "Stressed"]; 
// ----------------------------------------------------------------------

// Utility to preprocess image for the TFJS model (with error handling)
const preprocessImage = (imageSrc, inputSize) => {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = imageSrc;

    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        canvas.width = inputSize;
        canvas.height = inputSize;
        
        ctx.drawImage(img, 0, 0, inputSize, inputSize); 
        const tensor = tf.browser.fromPixels(canvas).toFloat();
        const normalizedTensor = tensor.div(255.0); 
        // Dispose original tensor after creating normalized version
        tensor.dispose();
        const finalTensor = normalizedTensor.expandDims(0); 
        // Dispose normalized tensor after creating final tensor
        normalizedTensor.dispose();
        
        resolve(finalTensor);
      } catch (error) {
        reject(new Error(`Error preprocessing image: ${error.message}`));
      }
    };

    img.onerror = () => {
      reject(new Error('Failed to load image for preprocessing'));
    };
  });
};

// Function to generate random sensor data (remains unchanged)
const generateSensorData = () => ({
    soilMoisture: (Math.random() * (75 - 30) + 30).toFixed(1), 
    humidity: (Math.random() * (80 - 40) + 40).toFixed(1),     
    temperature: (Math.random() * (35 - 18) + 18).toFixed(1),  
});

// Determine final status by cross-validating ML prediction with segmentation results
const determineFinalStatus = ({ mlStatus, mlConfidence, segmentationResult }) => {
    const yellow = parseFloat(segmentationResult?.yellowishPercentage ?? "0");
    const black = parseFloat(segmentationResult?.blackSpotPercentage ?? "0");

    // Treat as stressed only when damage is clearly above safe thresholds
    const hasClearDamage =
        black >= 2.5 ||
        yellow >= 6 ||
        (yellow >= 3 && black >= 1);

    if (hasClearDamage) {
        // Only override ML if it's unsure (<70 confidence) when calling leaf healthy
        if (mlStatus === "Healthy" && mlConfidence < 70) {
            return "Stressed";
        }
        if (mlStatus === "Stressed") {
            return "Stressed";
        }
    }

    // When damage is low, default to Healthy even if ML flagged stressed with low confidence
    const minimalDamage = yellow < 2 && black < 0.8;
    if (minimalDamage && mlStatus === "Stressed" && mlConfidence < 80) {
        return "Healthy";
    }

    return mlStatus;
};

const computeCombinedConfidence = ({ status, mlConfidence, segmentationResult, sensorData }) => {
    const yellow = parseFloat(segmentationResult?.yellowishPercentage ?? "0");
    const black = parseFloat(segmentationResult?.blackSpotPercentage ?? "0");
    
    // ML confidence (weight: 50%)
    const mlScore = typeof mlConfidence === "number" && !Number.isNaN(mlConfidence)
        ? Math.min(100, Math.max(0, mlConfidence))
        : status === "Stressed" ? 60 : 80;
    
    // Segmentation-based confidence (weight: 35%)
    // Higher damage = lower confidence for healthy, higher for stressed
    const damageScore = Math.min(100, (yellow * 4) + (black * 10));
    let segmentationScore;
    if (status === "Stressed") {
        // For stressed: higher damage = higher confidence
        segmentationScore = Math.min(95, 40 + damageScore);
    } else {
        // For healthy: higher damage = lower confidence
        segmentationScore = Math.max(30, 100 - damageScore);
    }
    
    // Environmental factors (weight: 15%)
    const moisture = parseFloat(sensorData?.soilMoisture ?? "50");
    const humidity = parseFloat(sensorData?.humidity ?? "55");
    const temperature = parseFloat(sensorData?.temperature ?? "24");
    
    // Optimal ranges: moisture 45-60%, humidity 50-70%, temperature 20-28°C
    const moistureScore = moisture >= 45 && moisture <= 60 
        ? 100 
        : Math.max(0, 100 - Math.abs(moisture - 52.5) * 2.5);
    const humidityScore = humidity >= 50 && humidity <= 70 
        ? 100 
        : Math.max(0, 100 - Math.abs(humidity - 60) * 2);
    const temperatureScore = temperature >= 20 && temperature <= 28 
        ? 100 
        : Math.max(0, 100 - Math.abs(temperature - 24) * 5);
    const envScore = (moistureScore + humidityScore + temperatureScore) / 3;
    
    // Weighted combination
    const combined = (mlScore * 0.5) + (segmentationScore * 0.35) + (envScore * 0.15);
    
    // Final confidence should align with status
    const finalConfidence = status === "Stressed" 
        ? Math.min(95, Math.max(50, combined))
        : Math.max(50, Math.min(95, combined));
    
    return Math.round(finalConfidence * 10) / 10;
};


export default function App() {
	 const webcamRef = useRef(null);
	 const fileInputRef = useRef(null);
	 const [capturedImage, setCapturedImage] = useState(null);
	 const [segmentedImage, setSegmentedImage] = useState(null);
	 const [uploadedImages, setUploadedImages] = useState([]); // list of data URLs
	 const [segmentationResults, setSegmentationResults] = useState({}); // { src: { combined, yellowOnly, blackOnly, stats } }
	 const [uploadError, setUploadError] = useState("");
	 const [analysis, setAnalysis] = useState(null);
	 const [isAnalyzing, setIsAnalyzing] = useState(false);
	 
	 const [model, setModel] = useState(null); 
	 const [modelLoading, setModelLoading] = useState(true);
  const [sensorData, setSensorData] = useState(null); 

  // Load the model on component mount
  useEffect(() => {
    const loadModel = async () => {
      try {
        // Try loading with strict: false to handle weight mismatches
        // This is a workaround for BatchNormalization layer issues with Keras v3.10.0
        const loadedModel = await tf.loadLayersModel(MODEL_URL, {
          strict: false
        }); 
        
        // Note: For inference-only models, compilation is not required.
        // The model is already compiled during training and saved with its config.
        // Only compile if you need to retrain or fine-tune the model.
        // For inference, we can use the model directly.
        
        setModel(loadedModel);
        console.log("TFJS Model loaded successfully.");
      } catch (error) {
        console.error("Error loading TFJS model:", error);
        console.error("Model URL:", MODEL_URL);
        console.error("Error details:", error.message);
        
        // If strict: false doesn't work, try loading without options as fallback
        try {
          console.log("Attempting alternative loading method...");
          const loadedModel = await tf.loadLayersModel(MODEL_URL);
          setModel(loadedModel);
          console.log("TFJS Model loaded successfully (alternative method).");
        } catch (fallbackError) {
          console.error("Alternative loading method also failed:", fallbackError);
        }
      } finally {
        setModelLoading(false);
      }
    };
    loadModel();
  }, []); 

	 // Quick heuristic to detect plant-like content (dominant green pixels)
	 const validateImageIsPlant = (imageSrc) => {
	 	 return new Promise((resolve) => {
	 	 	 const img = new Image();
	 	 	 img.crossOrigin = "anonymous";
	 	 	 img.src = imageSrc;
	 	 	 img.onload = () => {
	 	 	 	 const canvas = document.createElement('canvas');
	 	 	 	 const ctx = canvas.getContext('2d');
	 	 	 	 const size = 128; // small sample size
	 	 	 	 canvas.width = size;
	 	 	 	 canvas.height = size;
	 	 	 	 ctx.drawImage(img, 0, 0, size, size);
	 	 	 	 const { data } = ctx.getImageData(0, 0, size, size);
	 	 	 	 let greenDominant = 0;
	 	 	 	 let validSamples = 0;
	 	 	 	 for (let i = 0; i < data.length; i += 16) { // sample every 4 pixels
	 	 	 	 	 const r = data[i];
	 	 	 	 	 const g = data[i + 1];
	 	 	 	 	 const b = data[i + 2];
	 	 	 	 	 const a = data[i + 3];
	 	 	 	 	 if (a < 10) continue; // skip transparent
	 	 	 	 	 // ignore very bright whites and very dark blacks
	 	 	 	 	 const brightness = (r + g + b) / 3;
	 	 	 	 	 if (brightness > 245 || brightness < 10) continue;
	 	 	 	 	 // green-dominant pixel heuristic
	 	 	 	 	 if (g > r + 15 && g > b + 15) greenDominant++;
	 	 	 	 	 validSamples++;
	 	 	 	 }
	 	 	 	 const greenRatio = validSamples ? greenDominant / validSamples : 0;
	 	 	 	 // require at least 10% green-dominant pixels to consider as plant
	 	 	 	 resolve(greenRatio >= 0.10);
	 	 	 };
	 	 });
	 };

	 // Capture and Upload Handlers (updated to call generateSensorData)
	 const captureImage = async () => {
	 	 const imageSrc = webcamRef.current.getScreenshot();
	 	 if (!imageSrc) return;
	 	 const isPlant = await validateImageIsPlant(imageSrc);
	 	 if (!isPlant) {
	 	 	 setUploadError("Wrong image uploaded. Please capture a plant leaf.");
	 	 	 return;
	 	 }
	 	 setUploadError("");
	 	 setCapturedImage(imageSrc);
	 	 setUploadedImages((prev) => [...prev, imageSrc]);
	 	 setSegmentationResults((prev) => ({ ...prev }));
	 	 setSegmentedImage(null);
	 	 setAnalysis(null);
	    const reading = generateSensorData();
	    setSensorData(reading);
	 };

	 const handleFileUpload = (event) => {
	 	 const files = Array.from(event.target.files || []);
	 	 if (!files.length) return;
	 	 const readers = files.map((file) => new Promise((resolve) => {
	 	 	 const reader = new FileReader();
	 	 	 reader.onload = (e) => resolve(e.target.result);
	 	 	 reader.readAsDataURL(file);
	 	 }));
	 	 Promise.all(readers).then((results) => {
	 	 	 const reading = generateSensorData();
	 	 	 setSensorData(reading);
 	 	 	 // validate each image and collect only plant-like images
 	 	 	 Promise.all(results.map((src) => validateImageIsPlant(src))).then((flags) => {
 	 	 	 	 const valid = results.filter((_, i) => flags[i]);
 	 	 	 	 const invalidCount = results.length - valid.length;
 	 	 	 	 if (invalidCount > 0) {
 	 	 	 	 	 setUploadError(`${invalidCount} non-plant image(s) skipped. Please upload leaf photos.`);
 	 	 	 	 } else {
 	 	 	 	 	 setUploadError("");
 	 	 	 	 }
 	 	 	 	 if (valid.length) {
 	 	 	 	 	 setUploadedImages((prev) => [...prev, ...valid]);
 	 	 	 	 	 setCapturedImage(valid[valid.length - 1]);
 	 	 	 	 }
 	 	 	 });
 	 	 	 setSegmentedImage(null);
 	 	 	 setAnalysis(null);
 	 	 });
	 };
  
  const resetAnalysis = () => {
    setCapturedImage(null);
    setSegmentedImage(null);
    setAnalysis(null);
    setUploadedImages([]);
    setSegmentationResults({});
    setSensorData(null); 
  };


	 // Segment image (Color Analysis) with separate overlays
	 const segmentImage = (imageSrc) => {
 	 	 // ... (omitted for brevity, remains unchanged)
 	 	 return new Promise((resolve) => {
 	 	 	 const img = new Image();
 	 	 	 img.crossOrigin = "anonymous";
 	 	 	 img.src = imageSrc;
 	 	 	 
 	 	 	 img.onload = () => {
 	 	 	 	 const canvas = document.createElement("canvas");
 	 	 	 	 const ctx = canvas.getContext("2d");
 	 	 	 	 canvas.width = img.width;
 	 	 	 	 canvas.height = img.height;
 	 	 	 	 ctx.drawImage(img, 0, 0);

 	 	 	 	 const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
 	 	 	 	 const data = imageData.data;
 	 	 	 	 
	 	 let leafPixels = 0;
	 	 let yellowishPixels = 0;
	 	 let blackSpotPixels = 0;

 	 	 	 	 const segmentedCanvas = document.createElement("canvas");
 	 	 	 	 const segmentedCtx = segmentedCanvas.getContext("2d");
 	 	 	 	 segmentedCanvas.width = canvas.width;
 	 	 	 	 segmentedCanvas.height = canvas.height;
 	 	 	 	 segmentedCtx.drawImage(img, 0, 0);

 	 	 	 	 const yellowishOverlay = document.createElement("canvas");
 	 	 	 	 const yellowishCtx = yellowishOverlay.getContext("2d");
 	 	 	 	 yellowishOverlay.width = canvas.width;
 	 	 	 	 yellowishOverlay.height = canvas.height;
 	 	 	 	 
 	 	 	 	 const blackSpotOverlay = document.createElement("canvas");
 	 	 	 	 const blackSpotCtx = blackSpotOverlay.getContext("2d");
 	 	 	 	 blackSpotOverlay.width = canvas.width;
 	 	 	 	 blackSpotOverlay.height = canvas.height;
 	 	 	 	 
	 	 for (let i = 0; i < data.length; i += 4) {
	 	 	 const r = data[i];
	 	 	 const g = data[i + 1];
	 	 	 const b = data[i + 2];

	 	 	 const brightness = (r + g + b) / 3;
	 	 	 const isLeafArea =
	 	 	 	 brightness > 60 &&
	 	 	 	 g > 70 &&
	 	 	 	 g >= b * 0.9 &&
	 	 	 	 (g >= r * 0.7 || r >= g * 0.9); // allow yellowish tones

	 	 	 if (isLeafArea) {
	 	 	 	 leafPixels++;
	 	 	 }

	 	 	 const isYellowish =
	 	 	 	 isLeafArea &&
	 	 	 	 r > 150 &&
	 	 	 	 g > 140 &&
	 	 	 	 b < 120 &&
	 	 	 	 r >= g * 0.9;

	 	 	 const isBlackSpot =
	 	 	 	 isLeafArea &&
	 	 	 	 brightness < 85 &&
	 	 	 	 r < 90 &&
	 	 	 	 g < 95 &&
	 	 	 	 b < 95;
	 	 	 
	 	 	 const x = (i / 4) % canvas.width;
	 	 	 const y = Math.floor((i / 4) / canvas.width);

	 	 	 if (isYellowish) {
	 	 	 	 yellowishCtx.fillStyle = "rgba(255, 255, 0, 0.5)";
	 	 	 	 yellowishCtx.fillRect(x, y, 1, 1);
	 	 	 	 yellowishPixels++;
	 	 	 } 
	 	 	 if (isBlackSpot) {
	 	 	 	 blackSpotCtx.fillStyle = "rgba(0, 0, 0, 0.7)";
	 	 	 	 blackSpotCtx.fillRect(x, y, 1, 1);
	 	 	 	 blackSpotPixels++;
	 	 	 }
	 	 }
 	 	 	 segmentedCtx.drawImage(yellowishOverlay, 0, 0);
 	 	 	 segmentedCtx.drawImage(blackSpotOverlay, 0, 0);

 	 	 	 // Create separate canvases: yellow-only and black-only
 	 	 	 const yellowOnlyCanvas = document.createElement("canvas");
 	 	 	 const yellowOnlyCtx = yellowOnlyCanvas.getContext("2d");
 	 	 	 yellowOnlyCanvas.width = canvas.width;
 	 	 	 yellowOnlyCanvas.height = canvas.height;
 	 	 	 // Only draw yellowish regions (no base image)
 	 	 	 yellowOnlyCtx.clearRect(0, 0, yellowOnlyCanvas.width, yellowOnlyCanvas.height);
 	 	 	 yellowOnlyCtx.drawImage(yellowishOverlay, 0, 0);

 	 	 	 const blackOnlyCanvas = document.createElement("canvas");
 	 	 	 const blackOnlyCtx = blackOnlyCanvas.getContext("2d");
 	 	 	 blackOnlyCanvas.width = canvas.width;
 	 	 	 blackOnlyCanvas.height = canvas.height;
 	 	 	 // Only draw black spot regions (no base image)
 	 	 	 blackOnlyCtx.clearRect(0, 0, blackOnlyCanvas.width, blackOnlyCanvas.height);
 	 	 	 blackOnlyCtx.drawImage(blackSpotOverlay, 0, 0);

 	 	 	 // Compute percentages for overlays
	 	 const totalLeafPixels = leafPixels || canvas.width * canvas.height;
	 	 const yellowishPercentage = (yellowishPixels / totalLeafPixels) * 100;
	 	 const blackSpotPercentage = (blackSpotPixels / totalLeafPixels) * 100;

 	 	 	 resolve({
 	 	 	 	 segmentedImage: segmentedCanvas.toDataURL(),
 	 	 	 	 yellowOnlyImage: yellowOnlyCanvas.toDataURL(),
 	 	 	 	 blackOnlyImage: blackOnlyCanvas.toDataURL(),
 	 	 	 	 yellowishPercentage: yellowishPercentage.toFixed(2),
 	 	 	 	 blackSpotPercentage: blackSpotPercentage.toFixed(2),
 	 	 	 });
 	 	 };
 	 	 });
 	 };

	 // Analyze all uploaded images using color analysis and store results per image
	 const analyzeUploadedImages = async () => {
 	 	 if (!uploadedImages.length) return;
 	 	 setIsAnalyzing(true);
 	 	 let envReadings = sensorData;
 	 	 if (!envReadings) {
 	 	 	 envReadings = generateSensorData();
 	 	 	 setSensorData(envReadings);
 	 	 }
 	 	 const results = {};
	 	 for (const src of uploadedImages) {
	 	 	 // Run segmentation for overlays and percentages
	 	 const segmentationResult = await segmentImage(src);
	 	 	 // Try ML model if available
	 	 let mlStatus = "Unknown";
	 	 let mlConf = 0;
	 	 	 try {
	 	 	 	 if (model && !modelLoading) {
	 	 	 	 	 const inputTensor = await preprocessImage(src, MODEL_INPUT_SIZE);
	 	 	 	 	 const pred = model.predict(inputTensor);
	 	 	 	 	 const data = await pred.data();
	 	 	 	 	 pred.dispose();
	 	 	 	 	 const val = data[0];
	 	 	 	 	 const isStressed = val >= 0.5;
	 	 	 	 	 mlStatus = isStressed ? CLASS_LABELS[1] : CLASS_LABELS[0];
	 	 	 	 	 mlConf = Math.round((isStressed ? val : 1 - val) * 1000) / 10;
	 	 	 	 	 inputTensor.dispose();
	 	 	 	 } else {
	 	 	 	 // fallback using segmentation thresholds
	 	 	 	 const y = parseFloat(segmentationResult.yellowishPercentage);
	 	 	 	 const b = parseFloat(segmentationResult.blackSpotPercentage);
	 	 	 	 const stressed = b >= 2.5 || y >= 6 || (y >= 3 && b >= 1);
	 	 	 	 	 mlStatus = stressed ? CLASS_LABELS[1] : CLASS_LABELS[0];
	 	 	 	 	 mlConf = stressed ? Math.max(65, 100 - (b * 5 + y * 3)) : 90;
	 	 	 	 }
	 	 	 } catch (e) {
	 	 	 	 console.error("Per-image ML inference failed: ", e);
	 	 	 	 // fallback using segmentation
	 	 	 	 const y = parseFloat(segmentationResult.yellowishPercentage);
	 	 	 	 const b = parseFloat(segmentationResult.blackSpotPercentage);
	 	 	 	 const stressed = b >= 2.5 || y >= 6 || (y >= 3 && b >= 1);
	 	 	 	 mlStatus = stressed ? CLASS_LABELS[1] : CLASS_LABELS[0];
	 	 	 	 mlConf = stressed ? Math.max(65, 100 - (b * 5 + y * 3)) : 90;
	 	 	 }
	 	 	 const finalStatus = determineFinalStatus({
	 	 	 	 mlStatus,
	 	 	 	 mlConfidence: mlConf,
	 	 	 	 segmentationResult,
	 	 	 });
	 	 	 const combinedConfidence = computeCombinedConfidence({
	 	 	 	 status: finalStatus,
	 	 	 	 mlConfidence: mlConf,
	 	 	 	 segmentationResult,
	 	 	 	 sensorData: envReadings,
	 	 	 });
	 	 	 results[src] = {
	 	 	 	 ...segmentationResult,
	 	 	 	 status: finalStatus,
	 	 	 	 mlConfidence: Math.round(mlConf * 10) / 10,
	 	 	 	 combinedConfidence,
	 	 	 	 env: envReadings,
	 	 	 };
	 	 }
 	 	 setSegmentationResults(results);
 	 	 setIsAnalyzing(false);
 	 };


	 // Simple analysis logic (Updated to only use "Healthy" and "Stressed")
	 const analyzeImageSimple = async () => {
	   setIsAnalyzing(true);
     if (!sensorData) setSensorData(generateSensorData());

	   const segmentationResult = await segmentImage(capturedImage);
	   setSegmentedImage(segmentationResult.segmentedImage);

	   const yellowishPercent = parseFloat(segmentationResult.yellowishPercentage);
	   const blackSpotPercent = parseFloat(segmentationResult.blackSpotPercentage);

	   let status = "Healthy";
	   let confidence = 100;
	   let issues = [];

    // Simple analysis uses "Stressed" for any defect
	   if (blackSpotPercent > 2 || yellowishPercent > 5) {
	       status = "Stressed";
	       confidence = Math.max(60, 100 - (blackSpotPercent * 5 + yellowishPercent * 3));
	       issues.push(`Color Analysis: Potential stress detected (spots: ${blackSpotPercent}%, yellow: ${yellowishPercent}%)`);
	   } else if (yellowishPercent > 2 && blackSpotPercent > 0.5) {
	       status = "Stressed";
	       confidence = Math.max(65, 100 - (yellowishPercent + blackSpotPercent) * 4);
	       issues.push(`Color Analysis: Minor stress signs detected.`);
	   }
	   
	   setAnalysis({
	     status,
	     confidence: confidence.toFixed(1),
	     yellowishPercentage: segmentationResult.yellowishPercentage,
	     blackSpotPercentage: segmentationResult.blackSpotPercentage,
	     issues,
	   });
	   setIsAnalyzing(false);
	 }


	 // Analyze image using TFJS (High Accuracy) (Updated logic to map to "Stressed")
	 const analyzeImage = async () => {
	   if (!capturedImage) return;

	   if (modelLoading) {
	       alert("ML Model is still loading. Please wait a moment.");
	       return;
	   }
	   if (!model) {
	       alert("ML Model failed to load. Falling back to simple analysis.");
	       analyzeImageSimple(); 
	       return;
	   }

	   setIsAnalyzing(true);
	   setAnalysis(null);
     if (!sensorData) setSensorData(generateSensorData());


	   let tfjsStatus = "Unknown";
	   let tfjsConfidence = 0;
	   let inputTensor = null;
	   let predictions = null;

    try {
        // --- TFJS Classification ---
        inputTensor = await preprocessImage(capturedImage, MODEL_INPUT_SIZE); 
        predictions = model.predict(inputTensor);
        const predictionData = await predictions.data(); 
        
        // Dispose predictions tensor after getting data
        predictions.dispose();
        
        const predictionValue = predictionData[0]; // Output is 0 to 1
        
        // Decision: 0.5 is the threshold for Healthy (index 0) vs. Stressed/Diseased (index 1)
        const isStressed = predictionValue >= 0.5;
        
        // Map model output to only "Healthy" or "Stressed"
        if (isStressed) {
            tfjsStatus = CLASS_LABELS[1]; // "Stressed" (replaces 'Diseased')
            tfjsConfidence = predictionValue * 100; 
        } else {
            tfjsStatus = CLASS_LABELS[0]; // "Healthy"
            tfjsConfidence = (1 - predictionValue) * 100; 
        }
        
        // --- Manual Segmentation (for visual overlay and percentages) ---
        const segmentationResult = await segmentImage(capturedImage);
        setSegmentedImage(segmentationResult.segmentedImage);

        // --- Combine Results ---
        const issues = [`ML Prediction: ${tfjsStatus} (${tfjsConfidence.toFixed(1)}%)`];
        
        // Add manual analysis insights to issues list
        if (parseFloat(segmentationResult.blackSpotPercentage) > 0.5) {
            issues.push(`Color Analysis: Black spots detected (${segmentationResult.blackSpotPercentage}%)`);
        }
        if (parseFloat(segmentationResult.yellowishPercentage) > 2) {
            issues.push(`Color Analysis: Yellowing detected (${segmentationResult.yellowishPercentage}%)`);
        }

        setAnalysis({
            status: tfjsStatus, 
            confidence: tfjsConfidence.toFixed(1),
            yellowishPercentage: segmentationResult.yellowishPercentage,
            blackSpotPercentage: segmentationResult.blackSpotPercentage,
            issues: issues,
        });

    } catch (error) {
        console.error("Error running TFJS inference:", error);
        console.error("Error details:", error.message);
        // Fall back to simple analysis if ML model fails
        analyzeImageSimple();
    } finally {
        // Clean up tensors to prevent memory leaks
        if (inputTensor) {
            inputTensor.dispose();
        }
        setIsAnalyzing(false);
    }
	 };


	 // Update getStatusColor to handle only Healthy and Stressed/Unknown
	 const getStatusColor = (status) => {
	   switch (status) {
	     case "Healthy":
	       return "#22c55e"; // Green
	     case "Stressed":
	       return "#eab308"; // Yellow/Amber
	     default:
	       return "#6b7280"; // Gray (for Unknown)
	   }
	 };

	 return (
	   <div style={{ 
        display: 'flex', 
        flexDirection: 'column', 
        alignItems: 'center', 
        padding: '20px' 
      }}>
	     <h1 style={{ textAlign: "center", color: "#bbf7d0", marginBottom: "20px" }}>
	       🌿 Plant Monitoring Dashboard
	     </h1>
      
      {/* Model Loading Status */}
      {modelLoading && (
        <p style={{ textAlign: "center", color: "#60a5fa", fontWeight: "bold" }}>
          ⏳ Loading Machine Learning Model...
        </p>
      )}
      {!modelLoading && model && (
        <p style={{ textAlign: "center", color: "#34d399", fontWeight: "bold" }}>
          ✅ ML Model Loaded Successfully.
        </p>
      )}
      {!modelLoading && !model && (
        <p style={{ textAlign: "center", color: "#f87171", fontWeight: "bold" }}>
          🚨 ML Model Failed to Load. Using Basic Color Analysis.
        </p>
      )}
      
      {/* Sensor Data Display */}
      {sensorData && (
        <div 
          className="card section" 
          style={{ 
            marginTop: "20px",
            padding: "15px",
            backgroundColor: "#052e2b",
            color: "#ecfdf5",
            border: "2px solid #34d399",
            maxWidth: "700px", 
            width: "100%",
          }}
        >
          <h2 style={{ color: "#a7f3d0", marginTop: 0 }}>📡 Environmental Data (Simulated)</h2>
          <div style={{ display: "flex", justifyContent: "space-around", flexWrap: "wrap", fontSize: "1.1em", fontWeight: "bold" }}>
            <p style={{ margin: "5px 10px", color: "#4ade80" }}>💧 Soil Moisture: {sensorData.soilMoisture}%</p>
            <p style={{ margin: "5px 10px", color: "#93c5fd" }}>☁️ Humidity: {sensorData.humidity}%</p>
            <p style={{ margin: "5px 10px", color: "#fb923c" }}>🌡️ Temperature: {sensorData.temperature}°C</p>
          </div>
        </div>
      )}

	     <div className="card section" style={{ textAlign: "center", maxWidth: "700px", width: "100%" }}>
	       <h2>📷 Capture or Upload Leaf Images for Analysis</h2>
	       <>
 	           <Webcam
 	             ref={webcamRef}
 	             audio={false}
 	             screenshotFormat="image/jpeg"
 	             style={{
 	               width: "480px",
 	               height: "360px",
 	               borderRadius: "10px",
 	               border: "2px solid #ccc",
 	               marginTop: "15px",
 	               maxWidth: "100%", 
 	             }}
 	           />
 	           <br />
 	           <div style={{ marginTop: "15px" }}>
 	             <button className="btn" onClick={captureImage}>
 	               📸 Capture Image
 	             </button>
 	             <input
 	               ref={fileInputRef}
 	               type="file"
 	               accept="image/*"
 	               multiple
 	               onChange={handleFileUpload}
 	               style={{ display: "none" }}
 	             />
 	             <button
 	               className="btn btn-secondary"
 	               onClick={() => fileInputRef.current?.click()}
 	             >
 	               📁 Upload Images
 	             </button>
 	           </div>
 	       </>
 	     </div>
 	     {uploadError && (
 	 	 	 <p style={{ color: "#f87171", fontWeight: "bold", marginTop: 8 }}>{uploadError}</p>
 	 	 )}
 	     {/* Gallery and results */}
 	     {uploadedImages.length > 0 && (
 	 	 <div className="card section" style={{ marginTop: "20px", maxWidth: "1000px", width: "100%" }}>
 	 	 	 <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
 	 	 	 	 <h2>🖼️ Uploaded Images</h2>
 	 	 	 	 <div>
 	 	 	 	 	 <button className="btn" onClick={resetAnalysis}>
 	 	 	 	 	 	 🔄 Clear All
 	 	 	 	 	 </button>
 	 	 	 	 	 <button className="btn" onClick={analyzeUploadedImages} disabled={isAnalyzing} style={{ marginLeft: 10, opacity: isAnalyzing ? 0.6 : 1 }}>
 	 	 	 	 	 	 {isAnalyzing ? "⏳ Analyzing..." : "🔍 Analyze Images"}
 	 	 	 	 	 </button>
 	 	 	 	 </div>
 	 	 	 </div>

 	 	 	 <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: "20px", marginTop: "15px" }}>
 	 	 	 	 {uploadedImages.map((src, idx) => {
 	 	 	 	 	 const res = segmentationResults[src];
 	 	 	 	 	 const env = res?.env ?? sensorData;
 	 	 	 	 	 return (
 	 	 	 	 	 	 <div key={idx} style={{ border: "2px solid #e5e7eb", borderRadius: 10, padding: 10, background: "#fff", color: "#111827" }}>
 	 	 	 	 	 	 	 <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
 	 	 	 	 	 	 	 	 <h3 style={{ margin: 0 }}>Image {idx + 1}</h3>
 	 	 	 	 	 	 	 	 {res && (
 	 	 	 	 	 	 	 	 	 <div style={{ fontWeight: 600, color: getStatusColor(res.status) }}>
 	 	 	 	 	 	 	 	 	 	 Leaf is {res.status}
 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 )}
 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 <img src={src} alt={`Original ${idx+1}`} style={{ width: "100%", borderRadius: 8, border: "1px solid #ddd" }} />
 	 	 	 	 	 	 	 {res && (
 	 	 	 	 	 	 	 	 <div style={{ marginTop: 10 }}>
 	 	 	 	 	 	 	 	 	 <div style={{ display: "flex", gap: 10 }}>
 	 	 	 	 	 	 	 	 	 	 <div style={{ flex: 1 }}>
 	 	 	 	 	 	 	 	 	 	 	 <div style={{ fontWeight: 600, marginBottom: 6, color: "#111827" }}>🟡 Yellowish Overlay</div>
 	 	 	 	 	 	 	 	 	 	 	 <img src={res.yellowOnlyImage} alt={`Yellowish ${idx+1}`} style={{ width: "100%", borderRadius: 8, border: "1px solid #ddd" }} />
 	 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 	 	 <div style={{ flex: 1 }}>
 	 	 	 	 	 	 	 	 	 	 	 <div style={{ fontWeight: 600, marginBottom: 6, color: "#111827" }}>⚫ Black Spots Overlay</div>
 	 	 	 	 	 	 	 	 	 	 	 <img src={res.blackOnlyImage} alt={`Black ${idx+1}`} style={{ width: "100%", borderRadius: 8, border: "1px solid #ddd" }} />
 	 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 	 <div style={{ marginTop: 8, fontSize: 14, color: "#111827" }}>
 	 	 	 	 	 	 	 	 	 	 <b>Confidence (all factors):</b> {res.combinedConfidence}%
 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 	 <div style={{ marginTop: 4, fontSize: 13, color: "#374151" }}>
 	 	 	 	 	 	 	 	 	 	 <b>Yellowish %:</b> {res.yellowishPercentage}% &nbsp; | &nbsp; <b>Black Spots %:</b> {res.blackSpotPercentage}%
 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 	 <div style={{ marginTop: 4, fontSize: 13, color: "#4b5563" }}>
 	 	 	 	 	 	 	 	 	 	 	 <b>Soil Moisture:</b> {env?.soilMoisture ?? "–"}% &nbsp; | &nbsp;
 	 	 	 	 	 	 	 	 	 	 	 <b>Humidity:</b> {env?.humidity ?? "–"}% &nbsp; | &nbsp;
 	 	 	 	 	 	 	 	 	 	 	 <b>Temperature:</b> {env?.temperature ?? "–"}°C
 	 	 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 	 </div>
 	 	 	 	 	 	 	 )}
 	 	 	 	 	 	 </div>
 	 	 	 	 	 );
 	 	 	 	 })}
 	 	 	 </div>
 	 	 </div>
 	     )}
 	   </div>
 	 );
}