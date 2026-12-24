package dev.twilitrealm.dusk;

import android.content.Context;
import android.content.SharedPreferences;
import android.os.Build;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.security.MessageDigest;

/**
 * Safe runtime .so hotfix loader for Dusklight Android (arm64-v8a).
 *
 * Watches /storage/emulated/0/Download/DuskHotfix/ (configurable) for libmain.so or
 * libdusklight.so, verifies ELF64 AArch64 header, copies changes into app-private
 * noBackupFilesDir/hotfix/libmain.so, marks it read-only (Android 14+ W^X requirement),
 * and loads it BEFORE SDLActivity loads the bundled APK library.
 *
 * Crash-loop safety: writes pending_boot before System.load() and clears it after a
 * healthy boot confirmation. Any crash during init or Throwable from System.load()
 * blacklists that SHA-256 and automatically falls back to the bundled APK libmain.so.
 */
public final class DuskHotfix {
    private static final String TAG = "DuskHotfix";
    private static final String PREFS_NAME = "dusk_hotfix";
    private static final String KEY_ENABLED = "enabled";
    private static final String KEY_FOLDER_PATH = "folder_path";
    private static final String KEY_PENDING_BOOT = "pending_boot";
    private static final String KEY_PENDING_SHA = "pending_sha";
    private static final String KEY_COPIED_SHA = "copied_sha";
    private static final String KEY_COPIED_SIZE = "copied_size";
    private static final String KEY_COPIED_MTIME = "copied_mtime";
    private static final String KEY_BLOCKED_SHA = "blocked_sha";
    private static final String KEY_LAST_ERROR = "last_error";

    public static final String DEFAULT_FOLDER_PATH = "/storage/emulated/0/Download/DuskHotfix";

    private static final long BOOT_CONFIRM_DELAY_MS = 8000L;

    private static volatile boolean sInitialized = false;
    private static volatile boolean sLoadedFromHotfix = false;
    private static volatile boolean sBootConfirmed = false;
    private static volatile String sLoadedSource = "Bundled APK";
    private static volatile String sLastError = "";
    private static volatile String sActiveSha = "";
    private static volatile Context sAppContext = null;

    private DuskHotfix() {}

    /**
     * Loads libc++_shared and either the hotfix libmain.so or lets SDL load the bundled APK one.
     * Returns true ONLY if the hotfix library was successfully loaded via System.load().
     */
    public static boolean loadMainIfHotfix(Context context) {
        if (sInitialized) {
            return sLoadedFromHotfix;
        }
        sInitialized = true;
        sAppContext = context.getApplicationContext();

        // Always load C++ runtime first so hotfix symbols resolve cleanly.
        try {
            System.loadLibrary("c++_shared");
        } catch (Throwable t) {
            Log.w(TAG, "Unable to preload libc++_shared: " + t.getMessage());
        }

        SharedPreferences prefs = prefs(sAppContext);

        // 1. Crash-loop guard: if the previous launch died before confirming boot, blacklist it.
        if (prefs.getBoolean(KEY_PENDING_BOOT, false)) {
            String crashedSha = prefs.getString(KEY_PENDING_SHA, "");
            String msg = "Auto-reverted to Bundled APK: previous hotfix crashed during startup";
            if (!crashedSha.isEmpty()) {
                prefs.edit()
                    .putString(KEY_BLOCKED_SHA, crashedSha)
                    .putBoolean(KEY_PENDING_BOOT, false)
                    .putString(KEY_PENDING_SHA, "")
                    .putString(KEY_LAST_ERROR, msg)
                    .apply();
            } else {
                prefs.edit()
                    .putBoolean(KEY_PENDING_BOOT, false)
                    .putString(KEY_LAST_ERROR, msg)
                    .apply();
            }
            sLastError = msg;
            sLoadedSource = "Bundled APK (reverted)";
            Log.w(TAG, msg + " (sha=" + shortSha(crashedSha) + ")");
            return false;
        }

        // 2. Respect user toggle.
        boolean enabled = prefs.getBoolean(KEY_ENABLED, true);
        if (!enabled) {
            sLoadedSource = "Bundled APK (hotfix off)";
            sLastError = prefs.getString(KEY_LAST_ERROR, "");
            return false;
        }

        // 3. Check Android 11+ / 16 storage access permission.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            sLoadedSource = "Bundled APK";
            sLastError = "All Files Access not granted (needed for Download/DuskHotfix)";
            prefs.edit().putString(KEY_LAST_ERROR, sLastError).apply();
            Log.i(TAG, sLastError);
            return false;
        }

        String folderPath = prefs.getString(KEY_FOLDER_PATH, DEFAULT_FOLDER_PATH);
        if (folderPath == null || folderPath.trim().isEmpty()) {
            folderPath = DEFAULT_FOLDER_PATH;
        }

        File candidate = findCandidateLibrary(new File(folderPath));
        if (candidate == null) {
            sLoadedSource = "Bundled APK";
            sLastError = "";
            return false;
        }

        // 4. Reject non-ELF64 AArch64 files before copying.
        if (!isArm64Elf(candidate)) {
            sLastError = "Ignored " + candidate.getName() + ": not an ELF64 arm64-v8a .so";
            prefs.edit().putString(KEY_LAST_ERROR, sLastError).apply();
            Log.w(TAG, sLastError);
            return false;
        }

        try {
            long size = candidate.length();
            long mtime = candidate.lastModified();
            String lastSha = prefs.getString(KEY_COPIED_SHA, "");
            long lastSize = prefs.getLong(KEY_COPIED_SIZE, -1L);
            long lastMtime = prefs.getLong(KEY_COPIED_MTIME, -1L);
            String blockedSha = prefs.getString(KEY_BLOCKED_SHA, "");

            File privateDir = new File(sAppContext.getNoBackupFilesDir(), "hotfix");
            if (!privateDir.exists() && !privateDir.mkdirs()) {
                throw new IllegalStateException("Cannot create " + privateDir.getAbsolutePath());
            }
            File dest = new File(privateDir, "libmain.so");

            boolean needsCopy = !dest.isFile() || size != lastSize || mtime != lastMtime || lastSha.isEmpty();
            String sha = lastSha;

            if (needsCopy) {
                sha = computeSha256(candidate);
                if (sha.equals(blockedSha)) {
                    sLastError = "Skipped blacklisted hotfix (" + shortSha(sha) + "); replace .so to retry";
                    sLoadedSource = "Bundled APK (blocked)";
                    Log.w(TAG, sLastError);
                    return false;
                }
                if (!dest.isFile() || !sha.equals(lastSha)) {
                    copyAtomicallyReadOnly(candidate, dest);
                    prefs.edit()
                        .putString(KEY_COPIED_SHA, sha)
                        .putLong(KEY_COPIED_SIZE, size)
                        .putLong(KEY_COPIED_MTIME, mtime)
                        .apply();
                }
            } else {
                if (sha.equals(blockedSha)) {
                    sLastError = "Skipped blacklisted hotfix (" + shortSha(sha) + "); replace .so to retry";
                    sLoadedSource = "Bundled APK (blocked)";
                    return false;
                }
                // Ensure read-only stays enforced on Android 14+/16 before dlopen.
                if (dest.canWrite() && !dest.setReadOnly()) {
                    Log.w(TAG, "Warning: setReadOnly() returned false for " + dest.getAbsolutePath());
                }
            }

            // 5. Write pending-boot marker BEFORE System.load().
            prefs.edit()
                .putBoolean(KEY_PENDING_BOOT, true)
                .putString(KEY_PENDING_SHA, sha)
                .putString(KEY_LAST_ERROR, "")
                .apply();

            System.load(dest.getAbsolutePath());

            sLoadedFromHotfix = true;
            sActiveSha = sha;
            sLoadedSource = "Hotfix (" + candidate.getName() + " " + shortSha(sha) + ")";
            sLastError = "";
            Log.i(TAG, "Loaded hotfix library: " + dest.getAbsolutePath() + " sha=" + shortSha(sha));

            // Confirm boot automatically after 8s if native code stays alive.
            new Handler(Looper.getMainLooper()).postDelayed(DuskHotfix::markBootHealthy, BOOT_CONFIRM_DELAY_MS);
            return true;
        } catch (Throwable t) {
            String err = "Hotfix load failed (" + t.getClass().getSimpleName() + "): " + t.getMessage();
            prefs.edit()
                .putBoolean(KEY_PENDING_BOOT, false)
                .putString(KEY_PENDING_SHA, "")
                .putString(KEY_LAST_ERROR, err)
                .apply();
            sLastError = err;
            sLoadedSource = "Bundled APK (fallback)";
            Log.e(TAG, err, t);
            return false;
        }
    }

    /** Clears the crash-loop pending_boot marker once startup/first frame succeeds. */
    public static void markBootHealthy() {
        if (sBootConfirmed || sAppContext == null) {
            return;
        }
        sBootConfirmed = true;
        prefs(sAppContext).edit()
            .putBoolean(KEY_PENDING_BOOT, false)
            .putString(KEY_PENDING_SHA, "")
            .apply();
        Log.i(TAG, "Hotfix boot confirmed healthy");
    }

    /** Called from C++ JNI (ImGui / Settings). */
    public static boolean isEnabled() {
        return sAppContext == null || prefs(sAppContext).getBoolean(KEY_ENABLED, true);
    }

    public static void setEnabled(boolean enabled) {
        if (sAppContext == null) {
            return;
        }
        prefs(sAppContext).edit().putBoolean(KEY_ENABLED, enabled).apply();
    }

    public static String getFolderPath() {
        if (sAppContext == null) {
            return DEFAULT_FOLDER_PATH;
        }
        return prefs(sAppContext).getString(KEY_FOLDER_PATH, DEFAULT_FOLDER_PATH);
    }

    public static void setFolderPath(String path) {
        if (sAppContext == null || path == null || path.trim().isEmpty()) {
            return;
        }
        prefs(sAppContext).edit().putString(KEY_FOLDER_PATH, path.trim()).apply();
    }

    public static String getLoadedSource() {
        return sLoadedSource;
    }

    public static String getLastError() {
        return sLastError != null ? sLastError : "";
    }

    public static boolean isLoadedFromHotfix() {
        return sLoadedFromHotfix;
    }

    public static void revertToBundled() {
        if (sAppContext == null) {
            return;
        }
        prefs(sAppContext).edit()
            .putBoolean(KEY_ENABLED, false)
            .putBoolean(KEY_PENDING_BOOT, false)
            .putString(KEY_PENDING_SHA, "")
            .putString(KEY_COPIED_SHA, "")
            .putLong(KEY_COPIED_SIZE, -1L)
            .putLong(KEY_COPIED_MTIME, -1L)
            .putString(KEY_LAST_ERROR, "Reverted to Bundled APK (restart app to apply)")
            .apply();
        File privateDir = new File(sAppContext.getNoBackupFilesDir(), "hotfix");
        File dest = new File(privateDir, "libmain.so");
        if (dest.exists()) {
            // Make writable so delete succeeds on all OEM filesystems.
            dest.setWritable(true, true);
            dest.delete();
        }
        sLastError = "Reverted to Bundled APK (restart app to apply)";
    }

    private static SharedPreferences prefs(Context ctx) {
        return ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
    }

    private static File findCandidateLibrary(File dir) {
        if (!dir.isDirectory()) {
            return null;
        }
        File main = new File(dir, "libmain.so");
        if (main.isFile() && main.length() > 1024) {
            return main;
        }
        File dusk = new File(dir, "libdusklight.so");
        if (dusk.isFile() && dusk.length() > 1024) {
            return dusk;
        }
        return null;
    }

    private static boolean isArm64Elf(File file) {
        byte[] hdr = new byte[20];
        try (InputStream in = new FileInputStream(file)) {
            int n = in.read(hdr);
            if (n < 20) {
                return false;
            }
            // ELF magic: 0x7F 'E' 'L' 'F', class=2 (64-bit), e_machine=183 (0xB7, EM_AARCH64) LE
            int eMachine = (hdr[18] & 0xFF) | ((hdr[19] & 0xFF) << 8);
            return hdr[0] == 0x7F && hdr[1] == 'E' && hdr[2] == 'L' && hdr[3] == 'F'
                && hdr[4] == 2 && eMachine == 183;
        } catch (Throwable t) {
            return false;
        }
    }

    private static String computeSha256(File file) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[65536];
        try (InputStream in = new FileInputStream(file)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                md.update(buf, 0, n);
            }
        }
        byte[] digest = md.digest();
        StringBuilder sb = new StringBuilder(digest.length * 2);
        for (byte b : digest) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private static void copyAtomicallyReadOnly(File src, File dst) throws Exception {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".tmp");
        if (tmp.exists()) {
            tmp.setWritable(true, true);
            tmp.delete();
        }
        byte[] buf = new byte[65536];
        try (InputStream in = new FileInputStream(src);
             OutputStream out = new FileOutputStream(tmp)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
            out.flush();
        }
        // Android 14+/16 DCL requires executable code in app-private storage to be read-only.
        tmp.setReadable(true, true);
        tmp.setWritable(false, false);
        tmp.setReadOnly();
        if (dst.exists()) {
            dst.setWritable(true, true);
            dst.delete();
        }
        if (!tmp.renameTo(dst)) {
            throw new IllegalStateException("Failed to rename " + tmp + " to " + dst);
        }
        dst.setReadOnly();
    }

    private static String shortSha(String sha) {
        if (sha == null || sha.length() < 8) {
            return sha != null ? sha : "";
        }
        return sha.substring(0, 8);
    }
}
