package mobile;

import java.io.*;
import java.util.*;

/** Training pipe. Length-prefixed UTF-8 permits multiline comments. */
public final class Extract {
    static String read(DataInputStream in) throws IOException {
        byte[] data = new byte[in.readInt()];
        in.readFully(data);
        return new String(data, "UTF-8");
    }

    public static void main(String[] args) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(System.in));
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out));
        Set<String> emotes = new TreeSet<>();
        for (int i = in.readInt(); i > 0; i--) emotes.add(Features.normalize(read(in)));
        for (int i = in.readInt(); i > 0; i--) {
            String text = Features.mask(read(in), emotes);
            String name = Features.normalize(read(in));
            Features body = new Features();
            long[] keys = body.extract(text);
            long[] nick = new Features().extract(name);
            out.writeBoolean(!text.isEmpty());
            for (int value : body.stats) out.writeInt(value);
            for (long[] a : new long[][]{keys, nick}) {
                out.writeInt(a.length);
                for (long key : a) out.writeLong(key);
            }
        }
        out.flush();
    }
}
