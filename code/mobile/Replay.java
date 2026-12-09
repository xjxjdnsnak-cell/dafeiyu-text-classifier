package mobile;

import java.io.*;
import java.util.Arrays;
import java.util.Locale;

/** JVM or Android app_process. Reports per-comment latency excluding file I/O. */
public final class Replay {
    public static void main(String[] args) throws IOException {
        boolean refined = Boolean.getBoolean("mobile.refined") || (args.length > 3 && args[3].equals("refined"));
        long start = System.nanoTime();
        MobileClassifier model;
        try (InputStream in = new FileInputStream(args[0])) {
            model = new MobileClassifier(in);
        }
        double load = (System.nanoTime() - start) / 1e6;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])))) {
            int n = in.readInt();
            String[] texts = new String[n], names = new String[n];
            int[] levels = new int[n], vip = new int[n];
            for (int i = 0; i < n; i++) {
                texts[i] = Extract.read(in);
                names[i] = Extract.read(in);
                levels[i] = in.readInt();
                vip[i] = in.readInt();
            }
            int rounds = Integer.parseInt(args[2]);
            long[] ns = new long[n * rounds];
            StringBuilder flags = new StringBuilder(n);
            for (int i = 0; i < 500; i++) {
                int k = i % n;
                model.predict(texts[k], names[k], levels[k], vip[k]);
            }
            for (int i = 0; i < ns.length; i++) {
                int k = i % n;
                long t = System.nanoTime();
                MobileClassifier.Result r = model.predict(texts[k], names[k], levels[k], vip[k]);
                ns[i] = System.nanoTime() - t;
                char flag = (char) ('0' + ((refined ? r.refined : r.blocked) ? 1 : 0) + (r.blockedAtOnePercentBudget ? 2 : 0)
                        + (r.eligible ? 4 : 0) + 8 * r.mode.ordinal());
                if (i < n) flags.append(flag);
                else if (flags.charAt(k) != flag) throw new AssertionError("Unstable inference");
            }
            Arrays.sort(ns);
            System.out.printf(Locale.ROOT, "n=%d load_ms=%.3f p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f%n",
                    ns.length, load, ns[ns.length/2]/1e6, ns[ns.length*95/100]/1e6, ns[ns.length*99/100]/1e6);
            System.out.println(flags);
        }
    }
}
