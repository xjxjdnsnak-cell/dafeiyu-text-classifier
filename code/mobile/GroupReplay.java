package mobile;

import java.io.*;
import java.util.Arrays;
import java.util.Locale;

/** Cross-check optional same-video, same-author groups. Pass a round count for benchmarking. */
public final class GroupReplay {
    public static void main(String[] args) throws IOException {
        boolean refined = Boolean.getBoolean("mobile.refined") || (args.length > 3 && args[3].equals("refined"));
        try (InputStream file = new FileInputStream(args[0]);
             DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])))) {
            MobileClassifier model = new MobileClassifier(file);
            int n = in.readInt();
            String[] names = new String[n];
            int[] levels = new int[n], vip = new int[n];
            String[][] rows = new String[n][];
            for (int i = 0; i < n; i++) {
                names[i] = Extract.read(in);
                levels[i] = in.readInt();
                vip[i] = in.readInt();
                rows[i] = new String[in.readInt()];
                for (int j = 0; j < rows[i].length; j++) rows[i][j] = Extract.read(in);
            }
            int rounds = args.length > 2 ? Integer.parseInt(args[2]) : 1;
            long[] times = new long[n * rounds];
            int count = 0;
            String expected = null;
            for (int round = 0; round < rounds; round++) {
                StringBuilder flags = new StringBuilder();
                for (int i = 0; i < n; i++) {
                    long start = System.nanoTime();
                    MobileClassifier.Result[] out = model.predictGroup(rows[i], names[i], levels[i], vip[i]);
                    if (rows[i].length > 1 && round > 0) times[count++] = System.nanoTime() - start;
                    for (MobileClassifier.Result r : out) {
                        flags.append((char) ('0' + ((refined ? r.refined : r.blocked) ? 1 : 0) + (r.blockedAtOnePercentBudget ? 2 : 0)
                                + (r.eligible ? 4 : 0) + 8 * r.mode.ordinal()));
                    }
                }
                if (expected == null) expected = flags.toString();
                else if (!expected.contentEquals(flags)) throw new AssertionError("Unstable group inference");
            }
            if (count > 0) {
                Arrays.sort(times, 0, count);
                System.out.printf(Locale.ROOT, "groups=%d p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f max_ms=%.4f%n",
                        count, times[count/2]/1e6, times[count*95/100]/1e6, times[count*99/100]/1e6,
                        times[count-1]/1e6);
            }
            System.out.print(expected);
        }
    }
}
