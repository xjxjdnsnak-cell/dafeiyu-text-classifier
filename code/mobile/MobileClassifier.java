package mobile;

import java.io.*;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

/**
 * Immutable offline scorer. Construct once off the UI thread, e.g. with
 * new MobileClassifier(context.getAssets().open("mobile.bin")).
 * The caller owns the stream. Inputs beyond 1024 UTF-16 units are truncated.
 */
public final class MobileClassifier {
    public enum Mode { BODY, COMBINED, PROFILE, GROUP, GROUP_PROFILE }

    public static final class Result {
        public final Mode mode;
        public final boolean eligible, blocked, blockedAtOnePercentBudget;
        /** Uncalibrated margin. Compare only against this head's own cutoffs. */
        public final double margin;

        private Result(Mode mode, boolean eligible, double margin, Head head) {
            this.mode = mode;
            this.eligible = eligible;
            this.margin = margin;
            blocked = eligible && margin >= head.best;
            blockedAtOnePercentBudget = eligible && margin >= head.budget;
        }
    }

    private final Set<String> emotes = new HashSet<>();
    private final Linear text, nickname;
    private final Head[] heads = new Head[5];

    public MobileClassifier(InputStream source) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(source, 65536));
        if (in.readInt() != 0x44465332) throw new IOException("Expected DFS2");
        for (int i = count(in, 4096); i > 0; i--) {
            byte[] buf = new byte[count(in, 4096)];
            in.readFully(buf);
            emotes.add(Features.normalize(new String(buf, "UTF-8")));
        }
        text = new Linear(in);
        nickname = new Linear(in);
        for (int i = 0; i < heads.length; i++) heads[i] = new Head(in);
        if (in.read() != -1) throw new IOException("Unexpected data after model");
    }

    private static int count(DataInputStream in, int max) throws IOException {
        int n = in.readInt();
        if (n < 0 || n > max) throw new IOException("Invalid model length");
        return n;
    }

    public Result predict(String body) {
        return predict(body, null, -1, -1);
    }

    /** Pass null for an unavailable nickname and -1 for unknown level or vipType. */
    public Result predict(String body, String name, int level, int vipType) {
        String nick = name == null ? "" : Features.normalize(name);
        Mode mode = select(nick, level, vipType);
        return decide(mode, features(body, nameScore(nick), level, vipType));
    }

    private static Mode select(String nick, int level, int vipType) {
        return nick.isEmpty() ? Mode.BODY
                : level >= 0 && level <= 6 && vipType >= 0 && vipType <= 2 ? Mode.PROFILE : Mode.COMBINED;
    }

    private float nameScore(String nick) {
        return nick.isEmpty() ? 0 : (float) nickname.score(new Features().extract(nick));
    }

    private float[] features(String body, float nickScore, int level, int vipType) {
        String s = Features.mask(body == null ? "" : body, emotes);
        if (s.isEmpty()) return null;
        Features features = new Features();
        long[] keys = features.extract(s);
        float[] x = new float[Features.DIM + 8];
        for (int i = 0; i < Features.DIM; i++) x[i] = features.stats[i];
        x[40] = (float) text.score(keys);
        x[41] = nickScore;
        x[42] = level;
        x[43] = vipType;
        return x;
    }

    private Result decide(Mode mode, float[] x) {
        Head head = heads[mode.ordinal()];
        return new Result(mode, x != null, x == null ? Double.NEGATIVE_INFINITY : head.score(x), head);
    }

    /** Optional. Supply distinct loaded comments from ONE author in ONE video, in display order.
     * Never group by nickname alone. No identity or history is cached by this class. */
    public Result[] predictGroup(String[] bodies, String name, int level, int vipType) {
        String nick = name == null ? "" : Features.normalize(name);
        Mode single = select(nick, level, vipType);
        float nickScore = nameScore(nick);
        float[][] rows = new float[bodies.length][];
        int n = 0;
        double sum = 0;
        float max = Float.NEGATIVE_INFINITY, min = Float.POSITIVE_INFINITY;
        for (int i = 0; i < bodies.length; i++) {
            float[] x = rows[i] = features(bodies[i], nickScore, level, vipType);
            if (x == null) continue;
            n++;
            sum += x[40];
            max = Math.max(max, x[40]);
            min = Math.min(min, x[40]);
        }
        Result[] results = new Result[bodies.length];
        for (int i = 0; i < rows.length; i++) {
            float[] x = rows[i];
            Mode mode = single;
            if (x != null && n >= 2 && single != Mode.BODY) {
                mode = single == Mode.PROFILE ? Mode.GROUP_PROFILE : Mode.GROUP;
                x[44] = n;
                x[45] = max;
                x[46] = min;
                x[47] = (float) (sum / n);
            }
            results[i] = decide(mode, x);
        }
        return results;
    }

    private static final class Linear {
        final long[] keys;
        final short[] weights;
        final double scale, bias;

        Linear(DataInputStream in) throws IOException {
            int size = count(in, 500000);
            scale = in.readDouble();
            bias = in.readDouble();
            keys = new long[size];
            weights = new short[size];
            for (int i = 0; i < size; i++) keys[i] = in.readLong();
            for (int i = 0; i < size; i++) weights[i] = in.readShort();
        }

        double score(long[] input) {
            int hits = 0;
            long sum = 0;
            for (long key : input) {
                int index = Arrays.binarySearch(keys, key);
                if (index >= 0) {
                    sum += weights[index];
                    hits++;
                }
            }
            return bias + scale * sum / Math.sqrt(Math.max(hits, 1));
        }
    }

    private static final class Head {
        final double best, budget, bias;
        final Tree[] trees;

        Head(DataInputStream in) throws IOException {
            best = in.readDouble();
            budget = in.readDouble();
            trees = new Tree[count(in, 512)];
            bias = in.readDouble();
            for (int i = 0; i < trees.length; i++) trees[i] = new Tree(in);
        }

        double score(float[] x) {
            if (trees.length == 0) return x[40];
            double sum = bias;
            for (Tree tree : trees) sum += tree.score(x);
            return sum;
        }
    }

    private static final class Tree {
        final byte[] feature, left, right;
        final double[] value;

        Tree(DataInputStream in) throws IOException {
            int n = count(in, 127);
            if (n == 0) throw new IOException("Empty tree");
            feature = new byte[n];
            left = new byte[n];
            right = new byte[n];
            value = new double[n];
            for (int i = 0; i < n; i++) {
                feature[i] = in.readByte();
                left[i] = in.readByte();
                right[i] = in.readByte();
                value[i] = in.readDouble();
                if (feature[i] >= 0 && (feature[i] >= Features.DIM + 8 || left[i] <= i
                        || right[i] <= i || left[i] >= n || right[i] >= n))
                    throw new IOException("Invalid tree node");
            }
        }

        double score(float[] x) {
            int i = 0;
            while (feature[i] >= 0) i = x[feature[i]] <= value[i] ? left[i] : right[i];
            return value[i];
        }
    }
}
