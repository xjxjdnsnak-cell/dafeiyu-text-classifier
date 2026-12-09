package mobile;

import java.io.*;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.regex.Pattern;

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
        /** Opt-in calibrated decision. The two original operating points stay available. */
        public final boolean refined;
        public final double refinedMargin;

        private Result(Mode mode, boolean eligible, double margin, Head head, double calibrated) {
            this.mode = mode;
            this.eligible = eligible;
            this.margin = margin;
            refinedMargin = calibrated;
            refined = eligible && calibrated >= 0;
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
        return decide(mode, features(body, nameScore(nick), level, vipType), body, nick);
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

    private static final Pattern REQUEST = Pattern.compile(
            "装[一下上个这]|安装|下载|看看|试试|去学|学学|学一|帮我|给我|可不可以|能不|能否|如何|怎么|分享|有没有|可以吗|求|试一下");

    private double centered(Mode mode, float[] x) {
        Head h = heads[mode.ordinal()];
        return h.score(x) - h.best;
    }

    private Result decide(Mode mode, float[] x, String body, String nick) {
        Head h = heads[mode.ordinal()];
        if (x == null) return new Result(mode, false, Double.NEGATIVE_INFINITY, h, Double.NEGATIVE_INFINITY);
        double raw = h.score(x);
        double score = raw - h.best;
        if (mode == Mode.BODY) return new Result(mode, true, raw, h, score);

        // Center each head at its own validation cutoff before blending. All heads
        // reuse the same sparse projections. No repeated tokenization or history lookup.
        double combined = mode == Mode.COMBINED ? score : centered(Mode.COMBINED, x);
        boolean group = mode == Mode.GROUP_PROFILE || mode == Mode.GROUP;
        boolean profile = mode == Mode.GROUP_PROFILE || mode == Mode.PROFILE;
        if (profile) {
            double noProfile = group ? centered(Mode.GROUP, x) : combined;
            if (group) {
                score = .70 * score + .30 * centered(Mode.PROFILE, x);
                noProfile = .70 * noProfile + .30 * combined;
            }
            score = .55 * score + .45 * noProfile;
        } else {
            score += .5 * Math.max(0, centered(Mode.BODY, x) + 1);
        }

        String s = Features.normalize(body);
        double offset = .5;
        if (s.startsWith("@")) {
            int end = s.indexOf(' ');
            if (end > 1) {
                String target = s.substring(1, end);
                boolean self = nick.length() >= 2 && (target.equals(nick) || target.endsWith("/" + nick));
                if (self) {
                    // Self-mentions do not imply a request to another user.
                    score = Math.max(score, Math.min(centered(Mode.BODY, x), combined));
                } else if (REQUEST.matcher(s).region(end, s.length()).find()) {
                    offset -= 2.5;
                }
            }
        }
        // Avoid promoting short symbol art into a block on the calibration offset alone.
        if (x[1] + x[4] + x[5] < 2 && offset > 0) offset = 0;
        return new Result(mode, true, raw, h, score + offset);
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
            results[i] = decide(mode, x, bodies[i], nick);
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
