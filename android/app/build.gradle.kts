plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Release signing comes from the environment (set by CI, see .github/workflows/build.yml):
// VARGFELL_KEYSTORE (path to a .jks), VARGFELL_KEYSTORE_PASSWORD, VARGFELL_KEY_ALIAS, VARGFELL_KEY_PASSWORD.
// Without them the release APK is signed with the local debug key, so it always installs.
val releaseKeystore = System.getenv("VARGFELL_KEYSTORE")?.let { file(it) }?.takeIf { it.exists() }

android {
    namespace = "dev.vargfell.app"
    compileSdk = 35
    defaultConfig {
        applicationId = "dev.vargfell.app"
        minSdk = 29
        targetSdk = 35
        // CI passes the run number so every build can be installed over the previous one
        versionCode = (System.getenv("VARGFELL_VERSION_CODE") ?: "1").toInt()
        versionName = System.getenv("VARGFELL_VERSION_NAME") ?: "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    signingConfigs {
        if (releaseKeystore != null) {
            create("release") {
                storeFile = releaseKeystore
                storePassword = System.getenv("VARGFELL_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("VARGFELL_KEY_ALIAS")
                keyPassword = System.getenv("VARGFELL_KEY_PASSWORD") ?: System.getenv("VARGFELL_KEYSTORE_PASSWORD")
            }
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = if (releaseKeystore != null) signingConfigs.getByName("release") else signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    // The Rust engine ships as an executable named libvargfell.so so Android
    // extracts it to nativeLibraryDir, the one place an app may exec binaries.
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    val bom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(bom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}
