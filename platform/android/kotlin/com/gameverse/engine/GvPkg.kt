package com.gameverse.engine

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Native `.gvpkg` formatVersion 2 header reader (Kotlin mirror of
 * `packages/game-package/src/native.ts` / `gv/gvpkg.hpp`).
 *
 * Pure JVM, no Android dependencies: used to sniff a downloaded file
 * (v1 JSON vs v2 binary) and sanity-check the container before the
 * native runtime opens it. Full verification — whole-file SHA-256
 * against the server manifest, then trailer/section/asset hashes —
 * happens in the download client / native layer; a header check alone
 * never makes a package trusted.
 */
object GvPkg {
    const val FORMAT_VERSION = 2
    const val HEADER_SIZE = 64
    const val TRAILER_SIZE = 40
    private val MAGIC = byteArrayOf(0x47, 0x56, 0x50, 0x4B, 0x47, 0, 0, 0) // "GVPKG\0\0\0"
    private val TRAILER_MAGIC = "GVPKGEND".toByteArray(Charsets.US_ASCII)

    data class Header(
        val formatVersion: Int,
        val flags: Int,
        val sectionCount: Int,
        val totalSize: Long,
        val trailerOffset: Long,
    ) {
        val hasDeclarations: Boolean get() = flags and 0b10 != 0
        val hasSignatureSection: Boolean get() = flags and 0b01 != 0
    }

    fun isNativePackage(bytes: ByteArray): Boolean =
        bytes.size >= MAGIC.size && MAGIC.indices.all { bytes[it] == MAGIC[it] }

    /** Parse + bounds-check the header of an in-memory container. */
    fun parseHeader(bytes: ByteArray): Header? {
        if (!isNativePackage(bytes) || bytes.size < HEADER_SIZE + TRAILER_SIZE) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val formatVersion = buf.getShort(8).toInt() and 0xFFFF
        val headerSize = buf.getShort(10).toInt() and 0xFFFF
        val flags = buf.getInt(12)
        val sectionCount = buf.getInt(16)
        val totalSize = buf.getLong(24)
        val tableOffset = buf.getLong(32)
        val trailerOffset = buf.getLong(40)
        if (formatVersion != FORMAT_VERSION || headerSize != HEADER_SIZE) return null
        if (sectionCount < 1 || sectionCount > 16) return null
        if (totalSize != bytes.size.toLong()) return null
        if (tableOffset != HEADER_SIZE.toLong()) return null
        if (trailerOffset + TRAILER_SIZE != bytes.size.toLong()) return null
        val trailerMagicAt = (trailerOffset + 32).toInt()
        if (!TRAILER_MAGIC.indices.all { bytes[trailerMagicAt + it] == TRAILER_MAGIC[it] }) {
            return null
        }
        return Header(formatVersion, flags, sectionCount, totalSize, trailerOffset)
    }

    /** Header check without loading a whole (up to ~128 MB) package. */
    fun parseHeader(file: File): Header? {
        if (!file.isFile || file.length() < HEADER_SIZE + TRAILER_SIZE) return null
        return try {
            RandomAccessFile(file, "r").use { raf ->
                val head = ByteArray(HEADER_SIZE)
                raf.readFully(head)
                if (!isNativePackage(head)) return null
                val buf = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN)
                val formatVersion = buf.getShort(8).toInt() and 0xFFFF
                val headerSize = buf.getShort(10).toInt() and 0xFFFF
                val flags = buf.getInt(12)
                val sectionCount = buf.getInt(16)
                val totalSize = buf.getLong(24)
                val trailerOffset = buf.getLong(40)
                if (formatVersion != FORMAT_VERSION || headerSize != HEADER_SIZE) return null
                if (sectionCount < 1 || sectionCount > 16) return null
                if (totalSize != file.length()) return null
                if (trailerOffset + TRAILER_SIZE != file.length()) return null
                val trailerMagic = ByteArray(TRAILER_MAGIC.size)
                raf.seek(trailerOffset + 32)
                raf.readFully(trailerMagic)
                if (!trailerMagic.contentEquals(TRAILER_MAGIC)) return null
                Header(formatVersion, flags, sectionCount, totalSize, trailerOffset)
            }
        } catch (e: Exception) {
            null
        }
    }
}
