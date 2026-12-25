package decision;

import java.io.BufferedInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/** Reads the key/value metadata of a GGUF model file (the header only, never the tensors). */
public final class GgufMetadata {
  private static final int TYPE_UINT8 = 0;
  private static final int TYPE_INT8 = 1;
  private static final int TYPE_UINT16 = 2;
  private static final int TYPE_INT16 = 3;
  private static final int TYPE_UINT32 = 4;
  private static final int TYPE_INT32 = 5;
  private static final int TYPE_FLOAT32 = 6;
  private static final int TYPE_BOOL = 7;
  private static final int TYPE_STRING = 8;
  private static final int TYPE_ARRAY = 9;
  private static final int TYPE_UINT64 = 10;
  private static final int TYPE_INT64 = 11;
  private static final int TYPE_FLOAT64 = 12;

  private GgufMetadata() {}

  /**
   * The metadata of {@code file}: integers as {@link Long}, floats as {@link Double}, booleans as
   * {@link Boolean}, strings as {@link String}. Arrays are skipped.
   */
  public static Map<String, Object> read(Path file) throws IOException {
    try (InputStream in = new BufferedInputStream(Files.newInputStream(file), 1 << 16)) {
      Reader r = new Reader(in);
      byte[] magic = r.bytes(4);
      if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
        throw new IOException("decision: not a GGUF file: " + file);
      }
      long version = r.u32();
      if (version != 2 && version != 3) {
        throw new IOException("decision: unsupported GGUF version " + version + ": " + file);
      }
      r.i64(); // tensor count
      long kvCount = r.i64();
      Map<String, Object> meta = new HashMap<>();
      for (long i = 0; i < kvCount; i++) {
        String key = r.string();
        int type = (int) r.u32();
        if (type == TYPE_ARRAY) {
          int elementType = (int) r.u32();
          long count = r.i64();
          for (long j = 0; j < count; j++) {
            r.value(elementType);
          }
        } else {
          meta.put(key, r.value(type));
        }
      }
      return meta;
    } catch (EOFException e) {
      throw new IOException("decision: truncated GGUF file: " + file, e);
    }
  }

  /** Little-endian reads from a stream. */
  private static final class Reader {
    private final InputStream in;

    Reader(InputStream in) {
      this.in = in;
    }

    byte[] bytes(int n) throws IOException {
      byte[] b = in.readNBytes(n);
      if (b.length != n) {
        throw new EOFException();
      }
      return b;
    }

    long le(int n) throws IOException {
      byte[] b = bytes(n);
      long v = 0;
      for (int i = n - 1; i >= 0; i--) {
        v = (v << 8) | (b[i] & 0xFF);
      }
      return v;
    }

    long u32() throws IOException {
      return le(4);
    }

    long i64() throws IOException {
      return le(8);
    }

    String string() throws IOException {
      long n = i64();
      if (n < 0 || n > Integer.MAX_VALUE) {
        throw new IOException("decision: invalid GGUF string length " + n);
      }
      return new String(bytes((int) n), StandardCharsets.UTF_8);
    }

    Object value(int type) throws IOException {
      return switch (type) {
        case TYPE_UINT8 -> le(1);
        case TYPE_INT8 -> (long) (byte) le(1);
        case TYPE_UINT16 -> le(2);
        case TYPE_INT16 -> (long) (short) le(2);
        case TYPE_UINT32 -> le(4);
        case TYPE_INT32 -> (long) (int) le(4);
        case TYPE_FLOAT32 -> (double) Float.intBitsToFloat((int) le(4));
        case TYPE_BOOL -> le(1) != 0;
        case TYPE_STRING -> string();
        case TYPE_UINT64, TYPE_INT64 -> le(8);
        case TYPE_FLOAT64 -> Double.longBitsToDouble(le(8));
        default -> throw new IOException("decision: unknown GGUF value type " + type);
      };
    }
  }
}
