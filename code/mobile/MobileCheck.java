package mobile;

import java.io.*;
import java.util.Arrays;

/** Run with java mobile.MobileCheck <mobile.bin>. No private corpus is needed. */
public final class MobileCheck {
    private static void check(boolean condition) {
        if (!condition) throw new AssertionError();
    }

    public static void main(String[] args) throws IOException {
        MobileClassifier model;
        try (InputStream in = new FileInputStream(args[0])) {
            model = new MobileClassifier(in);
        }
        for (String s : new String[]{null, " ", "@甲 @乙", "回复 @小猫 : [doge]", "＠小猫！"}) {
            MobileClassifier.Result r = model.predict(s, "大肥鱼", 2, 0);
            check(!r.eligible && !r.blocked && !r.blockedAtOnePercentBudget && !r.refined);
        }
        check(model.predict("@甲 [普通文字]").eligible);
        check(model.predict("回复 @甲 : 今天天气很好。").margin
                == model.predict("回复 @乙 : 今天天气很好。").margin);
        check(model.predict("ＴＥＳＴ，　好").margin == model.predict("test, 好").margin);
        String sample = "今天下雨，出门记得带伞。";
        check(model.predict(sample).mode == MobileClassifier.Mode.BODY);
        check(model.predict(sample, "", 2, 0).mode == MobileClassifier.Mode.BODY);
        check(model.predict(sample, "小蓝", -1, 0).mode == MobileClassifier.Mode.COMBINED);
        check(model.predict(sample, "小蓝", 2, -1).mode == MobileClassifier.Mode.COMBINED);
        MobileClassifier.Result single = model.predict(sample, "小蓝", 2, 0);
        check(single.mode == MobileClassifier.Mode.PROFILE);
        MobileClassifier.Result[] one = model.predictGroup(new String[]{"@甲", sample}, "小蓝", 2, 0);
        check(!one[0].eligible && one[1].margin == single.margin && one[1].mode == single.mode);
        check(!one[0].refined && one[1].refinedMargin == single.refinedMargin);
        check(model.predict(sample).refined == model.predict(sample).blocked);
        MobileClassifier.Result request = model.predict("@春天 帮我安装这个", "秋天", 5, 1);
        MobileClassifier.Result self = model.predict("@秋天 帮我安装这个", "秋天", 5, 1);
        check(request.margin == self.margin);
        check(self.refinedMargin - request.refinedMargin >= 2.49999);
        String other = "🌙 这场雨下了好久";
        MobileClassifier.Result[] a = model.predictGroup(new String[]{sample, other}, "小蓝", 2, 0);
        MobileClassifier.Result[] b = model.predictGroup(new String[]{other, sample}, "小蓝", 2, 0);
        check(a[0].refinedMargin == b[1].refinedMargin && a[1].refinedMargin == b[0].refinedMargin);
        check(a[0].mode == MobileClassifier.Mode.GROUP_PROFILE);
        check(a[0].margin == b[1].margin && b[0].margin == a[1].margin);
        check(model.predictGroup(new String[]{sample, other}, "小蓝", -1, -1)[0].mode
                == MobileClassifier.Mode.GROUP);
        char[] longText = new char[4096];
        Arrays.fill(longText, '汉');
        check(Double.isFinite(model.predict(new String(longText)).margin));
        try {
            new MobileClassifier(new ByteArrayInputStream(new byte[]{0, 0, 0, 0}));
            throw new AssertionError("Invalid format accepted");
        } catch (IOException expected) {
            System.out.println("Mobile checks passed");
        }
    }
}
