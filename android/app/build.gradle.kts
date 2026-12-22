plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "dev.gpt2interp"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "dev.gpt2interp"
        minSdk = 28
        targetSdk = 35
        versionCode = 15
        versionName = "8.4"
        // Phones are arm64; CI adds x86_64 (-PfoldAbis=x86_64) only for the emulator that takes design screenshots.
        ndk { abiFilters += ((project.findProperty("foldAbis") as String?) ?: "arm64-v8a").split(",") }
        externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=c++_static", "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON") } }
    }

    // One fixed key for every version, so each new APK installs as an update (keeping the downloaded
    // model) instead of requiring an uninstall. The key is NOT in this repository: the build reads it from
    // FOLD_KEYSTORE (a file path) and FOLD_KEYSTORE_PASSWORD, which GitHub Actions fills from secrets.
    // Without them the build still works, signed with the standard debug key (installs only on a clean phone).
    val keystoreFile = System.getenv("FOLD_KEYSTORE")?.let { file(it) } ?: file("../keystore/gpt2interp.jks")
    val keystorePass = System.getenv("FOLD_KEYSTORE_PASSWORD")
    val haveKey = keystoreFile.exists() && !keystorePass.isNullOrEmpty()
    signingConfigs {
        if (haveKey) create("shared") {
            storeFile = keystoreFile
            storePassword = keystorePass
            keyAlias = System.getenv("FOLD_KEY_ALIAS") ?: "gpt2interp"
            keyPassword = System.getenv("FOLD_KEY_PASSWORD") ?: keystorePass
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("shared") ?: signingConfigs.getByName("debug")
        }
        debug { signingConfigs.findByName("shared")?.let { signingConfig = it } }
    }
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    // JavaMail's jars both carry these files; keep one copy.
    packaging { resources { excludes += listOf("META-INF/NOTICE.md", "META-INF/LICENSE.md", "META-INF/DEPENDENCIES", "META-INF/NOTICE", "META-INF/LICENSE") } }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.nanohttpd:nanohttpd:2.3.1")   // Share to iPhone: tiny web server
    implementation("com.google.zxing:core:3.5.3")     // Share to iPhone: QR code
    implementation("androidx.work:work-runtime-ktx:2.10.0")   // Agent mode: the daily run and report
    implementation("com.sun.mail:android-mail:1.6.7")         // Agent mode: its own inbox (IMAP to read, SMTP to send after your tap)
    implementation("com.sun.mail:android-activation:1.6.7")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
