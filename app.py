# ==============================================================
# 🌸 Azure Computer Vision - Image Analysis Demo (Stable SDK)
# Author: Ephy (Armely AI Foundry Hackathon)
# Description:
#   Analyzes an image (e.g., flower.jpg, litter.jpg) using Azure
#   Computer Vision API with azure-cognitiveservices-vision-computervision.
# ==============================================================

import os
from dotenv import load_dotenv
from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from azure.cognitiveservices.vision.computervision.models import VisualFeatureTypes
from msrest.authentication import CognitiveServicesCredentials

# --------------------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------------------
load_dotenv()

vision_key = os.getenv("AZURE_COMPUTER_VISION_KEY")
vision_endpoint = os.getenv("AZURE_COMPUTER_VISION_ENDPOINT")

if not vision_key or not vision_endpoint:
    raise ValueError("⚠️ Please set AZURE_COMPUTER_VISION_KEY and AZURE_COMPUTER_VISION_ENDPOINT in your .env file.")

# --------------------------------------------------------------
# 2. Initialize Computer Vision client
# --------------------------------------------------------------
computervision_client = ComputerVisionClient(
    vision_endpoint, CognitiveServicesCredentials(vision_key)
)

# --------------------------------------------------------------
# 3. Set image path (local file or URL)
# --------------------------------------------------------------
image_path = "3.jpg"  # Replace with any image file, e.g., litter.jpg
if not os.path.exists(image_path):
    raise FileNotFoundError(f"⚠️ Image not found: {image_path}")

# --------------------------------------------------------------
# 4. Analyze image
# --------------------------------------------------------------
print("🔍 Analyzing image, please wait...\n")

with open(image_path, "rb") as image_stream:
    analysis = computervision_client.analyze_image_in_stream(
        image_stream,
        visual_features=[
            VisualFeatureTypes.categories,
            VisualFeatureTypes.description,
            VisualFeatureTypes.tags,
            VisualFeatureTypes.objects,
        ],
    )

# --------------------------------------------------------------
# 5. Display results
# --------------------------------------------------------------
print("✅ Analysis complete!\n")

# Caption
if analysis.description and analysis.description.captions:
    caption = analysis.description.captions[0]
    print(f"🖼️ Caption: {caption.text} (Confidence: {caption.confidence:.2f})")

# Tags
if analysis.tags:
    print("\n🏷️ Tags:")
    for tag in analysis.tags:
        print(f" - {tag.name} ({tag.confidence:.2f})")

# Objects
if analysis.objects:
    print("\n📦 Objects detected:")
    for obj in analysis.objects:
        rect = obj.rectangle
        print(
            f" - {obj.object_property} (Confidence: {obj.confidence:.2f}) "
            f"at [X:{rect.x}, Y:{rect.y}, W:{rect.w}, H:{rect.h}]"
        )

# --------------------------------------------------------------
# 6. Save summary to file
# --------------------------------------------------------------
with open("analysis_result.txt", "w", encoding="utf-8") as f:
    if analysis.description and analysis.description.captions:
        f.write(f"Caption: {caption.text} (Confidence: {caption.confidence:.2f})\n\n")
    f.write("Tags:\n")
    for tag in analysis.tags:
        f.write(f" - {tag.name} ({tag.confidence:.2f})\n")
    if analysis.objects:
        f.write("\nObjects:\n")
        for obj in analysis.objects:
            f.write(f" - {obj.object_property} ({obj.confidence:.2f})\n")

print("\n📁 Results saved to analysis_result.txt")

# --------------------------------------------------------------
# 7. Optional: Check for litter or waste keywords
# --------------------------------------------------------------
keywords = ["litter", "trash", "waste", "plastic", "bottle", "paper", "garbage"]
detected_litter = [tag.name for tag in analysis.tags if tag.name.lower() in keywords]

if detected_litter:
    print("\n🗑️ Litter-related items detected:")
    for item in detected_litter:
        print(f" - {item}")
else:
    print("\n✅ No litter detected.")
