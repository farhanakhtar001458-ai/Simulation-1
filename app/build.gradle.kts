plugins {
    id("com.android.application")
}

android {
    namespace = "com.earthai.sim"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.earthai.sim"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.webkit:webkit:1.12.1")
}

// AGP 8.7.2 pulls kotlin-stdlib:1.8.22, which already contains the
// kotlin-stdlib-jdk7/jdk8 classes. Older transitive copies (e.g.
// kotlin-stdlib-jdk8:1.6.21) cause checkDebugDuplicateClasses to fail,
// so exclude the legacy artifacts everywhere.
configurations.all {
    exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk7")
    exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk8")
}
