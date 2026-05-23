# =====================================================
# YEH CODE APNE COLAB NOTEBOOK KE LAST CELL MEIN
# PASTE KAREIN AUR RUN KAREIN
# =====================================================

# Model save karein
model.save('/content/animals_model.keras')
print("✅ animals_model.keras saved!")

# Test karein ke sahi save hua
import tensorflow as tf
loaded = tf.keras.models.load_model('/content/animals_model.keras')
print("✅ Model successfully loaded!")
print(f"   Input shape: {loaded.input_shape}")
print(f"   Output shape: {loaded.output_shape}")

print("\n📁 Ab Google Colab mein FILES tab se download karein:")
print("   Left side mein folder icon click karein")
print("   animals_model.keras file pe right click → Download")
