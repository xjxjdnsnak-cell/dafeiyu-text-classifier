package mobile;

import java.util.Arrays;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Shared by training and Android inference. */
final class Features {
    private static final Pattern MENTION = Pattern.compile("@[^ @:,。!?\\[\\]【】]+");
    private static final Pattern BRACKET = Pattern.compile("\\[[^\\]]*\\]");
    private static final String STOPS = "。!?,、;:…—「」“”\".()~ ";
    static final int DIM = 40;
    final int[] stats = new int[DIM];
    private long[] keys = new long[512];
    private int used;

    static String normalize(String input) {
        StringBuilder b = new StringBuilder();
        boolean space = false;
        for (int i = 0; i < input.length() && b.length() < 1024;) {
            int c = input.codePointAt(i);
            i += Character.charCount(c);
            if (c >= 0xff01 && c <= 0xff5e) c -= 0xfee0;
            if (c <= 32 || c == 127 || c == 160 || c == 5760 || (8192 <= c && c <= 8207)
                    || c == 8232 || c == 8233 || c == 8239 || c == 8287 || c == 12288 || c == 65279) {
                space = b.length() > 0;
                continue;
            }
            if (space) b.append(' ');
            space = false;
            if ('A' <= c && c <= 'Z') c += 32;
            b.appendCodePoint(c);
        }
        return b.toString();
    }

    static String mask(String text, Set<String> emotes) {
        String s = normalize(text);
        Matcher m = MENTION.matcher(s);
        if (!m.find()) return s;
        String masked = m.replaceAll("@");
        String rest = masked.startsWith("回复 @") || masked.startsWith("回复@")
                ? masked.substring(2) : masked;
        Matcher b = BRACKET.matcher(rest);
        StringBuffer buf = new StringBuffer();
        while (b.find()) {
            if (emotes.contains(b.group())) b.appendReplacement(buf, "");
        }
        b.appendTail(buf);
        for (int i = 0; i < buf.length();) {
            int cp = buf.codePointAt(i);
            if (Character.isLetterOrDigit(cp)) return masked;
            i += Character.charCount(cp);
        }
        return "";
    }

    private void add(long h) {
        if (used == keys.length) keys = Arrays.copyOf(keys, used * 2);
        keys[used++] = h;
    }

    private void grams(int[] a, int n, int channel, int width) {
        for (int i = 0; i < n; i++) {
            long h = 0xcbf29ce484222325L ^ channel;
            for (int j = i; j < Math.min(i + width, n); j++) {
                h = (h ^ a[j]) * 0x100000001b3L;
                add(h);
            }
        }
    }

    long[] extract(String s) {
        int[] a = new int[s.length()+2];
        int n = 1;
        a[0] = -1;
        for (int i = 0; i < s.length();) {
            int cp = s.codePointAt(i);
            a[n++] = cp;
            i += Character.charCount(cp);
        }
        a[n] = -2;
        grams(a, n+1, 1, 3);
        int[] shape = new int[n+2];
        int[] punctuation = new int[n+2];
        int k = 1, p = 1, run = 0, longest = 0, repeats = 0, han = 0;
        shape[0] = punctuation[0] = -1;
        for (int i = 1; i < n; i++) {
            int c = a[i];
            boolean chinese = c >= 0x3400 && c <= 0x9fff;
            int symbol = chinese ? -3 : c >= 'a' && c <= 'z' ? -4
                    : c >= '0' && c <= '9' ? -5 : c > 0xffff ? -6 : c;
            if (symbol >= 0 || symbol != shape[k-1]) shape[k++] = symbol;
            if (chinese) han++;
            if (c == a[i-1]) repeats++;
            if (symbol == -4) stats[4]++;
            if (symbol == -5) stats[5]++;
            if (symbol == -6) stats[6]++;
            if (c == '[') stats[7]++;
            if (c == '@') stats[8]++;
            int stop = STOPS.indexOf(c);
            if (stop >= 0) {
                stats[10 + stop]++;
                punctuation[p++] = c;
                longest = Math.max(longest, run);
                run = 0;
            } else run++;
            if (i > 1 && i < n-1 && c == ' ') {
                if (a[i-1] >= 0x3400 && a[i+1] >= 0x3400) stats[30]++;
                if (a[i-1] < 128 && a[i+1] >= 0x3400) stats[31]++;
                if (a[i-1] >= 0x3400 && a[i+1] < 128) stats[32]++;
            }
        }
        shape[k] = punctuation[p] = -2;
        grams(shape, k+1, 2, 5);
        grams(punctuation, p+1, 3, 3);
        stats[0] = n-1;
        stats[1] = han;
        stats[2] = Math.max(longest, run);
        stats[3] = repeats;
        stats[9] = p-1;
        stats[33] = 100 * han / n;
        stats[34] = 100 * (p-1) / n;
        stats[35] = n / p;
        stats[36] = s.endsWith("。") ? 1 : 0;
        stats[37] = s.startsWith("回复 @") ? 1 : 0;
        stats[38] = s.startsWith("@") ? 1 : 0;
        stats[39] = s.indexOf("——") >= 0 ? 1 : 0;
        for (int j = 0; j < stats.length; j++) {
            for (int t = 1; t <= stats[j]; t += Math.max(1, t / 3))
                add(0x1f00000000000000L + j * 65536L + t);
        }
        Arrays.sort(keys, 0, used);
        int size = 0;
        for (int i = 0; i < used; i++) {
            if (size == 0 || keys[i] != keys[size-1]) keys[size++] = keys[i];
        }
        return Arrays.copyOf(keys, size);
    }
}
